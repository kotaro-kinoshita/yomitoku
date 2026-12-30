import numpy as np
import torch
import torch.nn.functional as F
import os
import unicodedata
from concurrent.futures import ThreadPoolExecutor

from .base import BaseModelCatalog, BaseModule
from .configs import (
    TextRecognizerPARSeqConfig,
    TextRecognizerPARSeqSmallConfig,
    TextRecognizerPARSeqV2Config,
    TextRecognizerPARSeqTinyConfig,
    TextRecognizerPARSeqLargeV41Config,
    TextRecognizerPARSeqTinyDynwV4Config,
    TextRecognizerPARSeqTinyDynwV5Config,
    TextRecognizerPARSeqMiddleDynwV5Config,
)
import cv2

from .data.dataset import ParseqDataset
from .data.functions import resize_with_padding
from .models import PARSeq
from .postprocessor import ParseqTokenizer as Tokenizer
from .utils.logger import set_logger
from .utils.misc import load_char_replace_table, load_charset
from .utils.visualizer import rec_visualizer

from .constants import ROOT_DIR
from .schemas import TextRecognizerSchema

import onnx
import onnxruntime

logger = set_logger(__name__, "INFO")


class TextRecognizerModelCatalog(BaseModelCatalog):
    def __init__(self):
        super().__init__()
        self.register("parseq", TextRecognizerPARSeqConfig, PARSeq)
        self.register("parseqv2", TextRecognizerPARSeqV2Config, PARSeq)
        self.register("parseq-small", TextRecognizerPARSeqSmallConfig, PARSeq)
        self.register("parseq-tiny", TextRecognizerPARSeqTinyConfig, PARSeq)
        self.register("parseq-large-v4_1", TextRecognizerPARSeqLargeV41Config, PARSeq)
        self.register(
            "parseq-tiny-dynw-v4",
            TextRecognizerPARSeqTinyDynwV4Config,
            PARSeq,
        )
        self.register(
            "parseq-tiny-dynw-v5",
            TextRecognizerPARSeqTinyDynwV5Config,
            PARSeq,
        )
        self.register(
            "parseq-middle-dynw-v5",
            TextRecognizerPARSeqMiddleDynwV5Config,
            PARSeq,
        )


class TextRecognizer(BaseModule):
    model_catalog = TextRecognizerModelCatalog()

    def __init__(
        self,
        model_name="parseq-middle-dynw-v5",
        path_cfg=None,
        device="cuda",
        visualize=False,
        from_pretrained=True,
        infer_onnx=False,
        rec_orientation_fallback=None,
        rec_orientation_fallback_thresh=None,
        batch_bucketing=None,
        dynamic_width=None,
        repetition_stop=None,
        num_parallel_batches=1,
        source_downscale=False,
        mps_split_decode=False,
    ):
        super().__init__()
        self.load_model(
            model_name,
            path_cfg,
            from_pretrained=from_pretrained,
        )
        self.charset = load_charset(self._cfg.charset)
        self.tokenizer = Tokenizer(self.charset)

        # Charsets trained without uniform NFKC normalization opt out of the
        # NFKC pass in postprocess and instead expand composite glyphs
        # (e.g. ℡ -> TEL) via an explicit per-character replacement table.
        self.nfkc_normalize = getattr(self._cfg, "nfkc_normalize", True)
        char_replace_table = getattr(self._cfg, "char_replace_table", None)
        self.char_replace_table = (
            load_char_replace_table(char_replace_table) if char_replace_table else None
        )

        self.device = device

        self.model.tokenizer = self.tokenizer
        self.model.eval()

        # Decode-time repetition early-stop (PyTorch path only). An
        # explicit argument overrides the model config.
        if repetition_stop is None:
            repetition_stop = getattr(self._cfg, "repetition_stop", True)
        self.repetition_stop = bool(repetition_stop)
        self.model.repetition_stop = self.repetition_stop

        self.visualize = visualize

        self.infer_onnx = infer_onnx
        # Explicit arguments override the model config.
        if rec_orientation_fallback is None:
            rec_orientation_fallback = self._cfg.rec_orientation_fallback
        if rec_orientation_fallback_thresh is None:
            rec_orientation_fallback_thresh = self._cfg.rec_orientation_fallback_thresh
        self.rec_orientation_fallback = bool(rec_orientation_fallback)
        self.rec_orientation_fallback_thresh = float(rec_orientation_fallback_thresh)
        self.batch_bucketing = (
            getattr(self._cfg.data, "batch_bucketing", False)
            if batch_bucketing is None
            else batch_bucketing
        )
        if dynamic_width is None:
            dynamic_width = getattr(self._cfg.data, "dynamic_width", False)
        # The ONNX model is exported with a fixed input shape, so
        # dynamic-width batching is only available on the PyTorch path.
        self.dynamic_width = dynamic_width and not infer_onnx
        # Number of mini-batches to run concurrently on CPU (1 = sequential).
        self.num_parallel_batches = num_parallel_batches
        # Downscale high-resolution source images once before cropping,
        # bounded by the smallest detected text height (the recognizer works
        # on 32px-tall crops, so extra source resolution is never used).
        self.source_downscale = source_downscale
        if not isinstance(mps_split_decode, bool):
            raise TypeError(
                f"mps_split_decode must be a bool, got {type(mps_split_decode).__name__}"
            )
        # Opt-in Apple Silicon MPS split: run the ViT encoder on MPS under
        # fp16 autocast and keep autoregressive decoding on CPU in fp32.
        # Only active for PyTorch inference on MPS.
        self.mps_split_decode = (
            mps_split_decode and self.device.type == "mps" and not infer_onnx
        )
        if mps_split_decode and not self.mps_split_decode:
            logger.warning(
                "mps_split_decode is only supported for PyTorch inference on MPS; "
                "ignoring."
            )

        if infer_onnx:
            name = self._cfg.hf_hub_repo.split("/")[-1]
            path_onnx = f"{ROOT_DIR}/onnx/{name}.onnx"
            if not os.path.exists(path_onnx):
                self.convert_onnx(path_onnx)

            self.model = None

            model = onnx.load(path_onnx)
            if torch.cuda.is_available() and device == "cuda":
                self.sess = onnxruntime.InferenceSession(
                    model.SerializeToString(), providers=["CUDAExecutionProvider"]
                )
            else:
                self.sess = onnxruntime.InferenceSession(model.SerializeToString())

        if self.model is not None:
            self.model.mps_split_decode = self.mps_split_decode
            if self.mps_split_decode:
                # Keep the autoregressive decoder on CPU in fp32 and move only
                # the ViT encoder to MPS; PARSeq.encode handles the fp16 autocast
                # and CPU hand-off.
                self.model.to("cpu")
                self.model.encoder.to(self.device)
            else:
                self.model.to(self.device)

    def preprocess(self, img, polygons):
        if polygons is None:
            h, w = img.shape[:2]
            polygons = [
                [
                    [0, 0],
                    [w, 0],
                    [w, h],
                    [0, h],
                ]
            ]

        dataset = ParseqDataset(
            self._cfg,
            img,
            polygons,
            num_workers=getattr(self._cfg.data, "num_workers", 8),
            dynamic_width=self.dynamic_width,
            source_downscale=self.source_downscale,
        )

        order = None
        if self.batch_bucketing and len(dataset) == len(polygons) and len(dataset) > 1:
            # Group crops with similar content widths (a proxy for text
            # length) into the same batch, so the AR decoding loop is not
            # gated by one long line per batch.
            order = np.argsort(dataset.content_widths).tolist()

        dataloader = self._make_mini_batch(dataset, order)

        return dataloader, polygons, dataset, order

    def _collate(self, mini_batch):
        if self.dynamic_width:
            # Pad each crop to the widest crop in the batch. The padding
            # value -1.0 matches the normalized black padding used at
            # training time ((0 - 0.5) / 0.5).
            max_w = max(data.shape[-1] for data in mini_batch)
            mini_batch = [
                F.pad(data, (0, max_w - data.shape[-1]), value=-1.0)
                for data in mini_batch
            ]
        return torch.stack(mini_batch, 0)

    def _make_mini_batch(self, dataset, order=None):
        indices = order if order is not None else range(len(dataset))

        # Opt-in dynamic batch size for the dynamic-width path: if the config
        # sets data.width_budget, size each batch by the padded-volume budget
        # (len(batch) * batch_max_width) instead of a fixed data.batch_size, so
        # narrow crops form large batches and wide crops small ones (constant
        # padded pixels per step). Best paired with batch_bucketing, which
        # feeds width-sorted `order` so batches stay width-homogeneous.
        width_budget = getattr(self._cfg.data, "width_budget", None)
        if self.dynamic_width and width_budget:
            max_batch_size = getattr(self._cfg.data, "max_batch_size", None)
            mini_batches = []
            mini_batch = []
            cur_max = 0
            for idx in indices:
                data = dataset[idx]
                w = data.shape[-1]
                new_max = w if w > cur_max else cur_max
                over_budget = (len(mini_batch) + 1) * new_max > width_budget
                over_count = (
                    max_batch_size is not None and len(mini_batch) >= max_batch_size
                )
                if mini_batch and (over_budget or over_count):
                    mini_batches.append(self._collate(mini_batch))
                    mini_batch = []
                    new_max = w
                mini_batch.append(data)
                cur_max = new_max
            if mini_batch:
                mini_batches.append(self._collate(mini_batch))
            return mini_batches

        mini_batches = []
        mini_batch = []
        for idx in indices:
            mini_batch.append(dataset[idx])

            if len(mini_batch) == self._cfg.data.batch_size:
                mini_batches.append(self._collate(mini_batch))
                mini_batch = []
        else:
            if len(mini_batch) > 0:
                mini_batches.append(self._collate(mini_batch))

        return mini_batches

    def _make_mini_batch_from_tensor(self, tensor):
        mini_batches = []
        batch_size = self._cfg.data.batch_size
        for i in range(0, len(tensor), batch_size):
            mini_batches.append(tensor[i : i + batch_size])
        return mini_batches

    def convert_onnx(self, path_onnx):
        img_size = self._cfg.data.img_size
        input = torch.randn(1, 3, *img_size, requires_grad=True)
        dynamic_axes = {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        }

        self.model.export_onnx = True
        torch.onnx.export(
            self.model,
            input,
            path_onnx,
            opset_version=16,
            input_names=["input"],
            output_names=["output"],
            do_constant_folding=False,
            dynamic_axes=dynamic_axes,
        )

    def postprocess(self, p, points):
        pred, score = self.tokenizer.decode(p)
        if self.nfkc_normalize:
            pred = [unicodedata.normalize("NFKC", x) for x in pred]
        if self.char_replace_table is not None:
            pred = [x.translate(self.char_replace_table) for x in pred]

        directions = []
        for point in points:
            point = np.array(point)
            w = np.linalg.norm(point[0] - point[1])
            h = np.linalg.norm(point[1] - point[2])

            direction = "vertical" if h > w * 2 else "horizontal"
            directions.append(direction)

        return pred, score, directions

    def _run_inference(self, data):
        if self.infer_onnx:
            input = data.numpy()
            results = self.sess.run(["output"], {"input": input})
            p = torch.tensor(results[0])
        else:
            with torch.inference_mode():
                data = data.to(self.device)
                p = self.model(data).softmax(-1)
        return p

    def _run_batch_inference(self, dataloader, points):
        # Mini-batches are independent, so on CPU they can run concurrently.
        # torch releases the GIL during model forward, so a thread pool with
        # a reduced intra-op thread count per worker uses the cores better
        # than one big sequential forward (measured ~1.3x, outputs identical).
        if (
            self.num_parallel_batches > 1
            and len(dataloader) > 1
            and not self.infer_onnx
            and self.device == "cpu"
        ):
            return self._run_batch_inference_parallel(dataloader, points)

        preds = []
        scores = []
        directions = []
        offset = 0
        for data in dataloader:
            batch_points = points[offset : offset + len(data)]
            p = self._run_inference(data)
            pred, score, direction = self.postprocess(p, batch_points)
            preds.extend(pred)
            scores.extend(score)
            directions.extend(direction)
            offset += len(data)
        return preds, scores, directions

    def _run_batch_inference_parallel(self, dataloader, points):
        n_workers = min(self.num_parallel_batches, len(dataloader))

        offsets = []
        offset = 0
        for data in dataloader:
            offsets.append(offset)
            offset += len(data)

        def work(i):
            data = dataloader[i]
            batch_points = points[offsets[i] : offsets[i] + len(data)]
            p = self._run_inference(data)
            return self.postprocess(p, batch_points)

        # Split the intra-op threads between the workers so the total stays
        # at the machine's core count; restored afterwards.
        n_threads = torch.get_num_threads()
        torch.set_num_threads(max(1, (os.cpu_count() or n_threads) // n_workers))
        try:
            with ThreadPoolExecutor(max_workers=n_workers) as executor:
                results = list(executor.map(work, range(len(dataloader))))
        finally:
            torch.set_num_threads(n_threads)

        preds = []
        scores = []
        directions = []
        for pred, score, direction in results:
            preds.extend(pred)
            scores.extend(score)
            directions.extend(direction)
        return preds, scores, directions

    def _prepare_fallback_batch(self, dataset, indices):
        img_size = self._cfg.data.img_size
        tensors = []
        for i in indices:
            rotated = cv2.rotate(dataset.roi_images[i], cv2.ROTATE_180)
            resized = resize_with_padding(
                rotated,
                img_size,
                resize_policy=getattr(self._cfg.data, "resize_policy", "downscale"),
            )
            tensor = dataset.transform(resized).unsqueeze(0)
            tensors.append(tensor)
        batch = torch.cat(tensors, dim=0)
        return self._make_mini_batch_from_tensor(batch)

    def _apply_orientation_fallback(self, dataset, points, preds, scores, directions):
        retry_indices = [
            i for i, s in enumerate(scores) if s < self.rec_orientation_fallback_thresh
        ]
        if len(retry_indices) == 0:
            return

        retry_points = [points[i] for i in retry_indices]
        retry_dataloader = self._prepare_fallback_batch(dataset, retry_indices)
        retry_preds, retry_scores, retry_directions = self._run_batch_inference(
            retry_dataloader, retry_points
        )

        for j, idx in enumerate(retry_indices):
            if (
                retry_scores[j] > scores[idx]
                and retry_scores[j] >= self.rec_orientation_fallback_thresh
            ):
                preds[idx] = retry_preds[j]
                scores[idx] = retry_scores[j]
                directions[idx] = retry_directions[j]

    def __call__(self, img, points=None, vis=None):
        """
        Apply the recognition model to the input image.

        Args:
            img (np.ndarray): target image(BGR)
            points (list): list of quadrilaterals. Each quadrilateral is represented as a list of 4 points sorted clockwise.
            vis (np.ndarray, optional): rendering image. Defaults to None.
        """

        dataloader, points, dataset, order = self.preprocess(img, points)

        if order is not None:
            sorted_points = [points[i] for i in order]
            preds, scores, directions = self._run_batch_inference(
                dataloader, sorted_points
            )
            # Restore the original (detection) order of the results.
            inverse = np.argsort(order)
            preds = [preds[i] for i in inverse]
            scores = [scores[i] for i in inverse]
            directions = [directions[i] for i in inverse]
        else:
            preds, scores, directions = self._run_batch_inference(dataloader, points)

        if self.rec_orientation_fallback:
            self._apply_orientation_fallback(dataset, points, preds, scores, directions)

        outputs = {
            "contents": preds,
            "scores": scores,
            "points": points,
            "directions": directions,
        }
        results = TextRecognizerSchema(**outputs)

        if self.visualize:
            if vis is None:
                vis = img.copy()
            vis = rec_visualizer(
                vis,
                results,
                font_size=self._cfg.visualize.font_size,
                font_color=tuple(self._cfg.visualize.color[::-1]),
                font_path=self._cfg.visualize.font,
            )

        return results, vis
