# Module Usage

This page explains how to use YomiToku as a Python library.

## Using Document Analyzer

The Document Analyzer performs OCR and layout analysis, integrating these results into a comprehensive analysis output. It can be used for various use cases, including paragraph and table structure analysis, extraction, and figure/table detection.

Following 4 models are utilized in the module:

- Text Recognizer
- Text Detector
- Layout Parser
- Table Structure Recognizer

<!--codeinclude-->
[demo/simple_document_analysis.py](../demo/simple_document_analysis.py)
<!--/codeinclude-->

| Option Name | Type | Description | Notes |
| :--- | :--- | :--- | :--- |
| `visualize` | `bool` | Specifies whether to visualize the processing results. | We recommend `False` if not for debugging. If `True`, the OCR results are returned as the 2nd return value and the layout analysis results as the 3rd return value. If `False`, `None` is returned. |
| `device` | `str` | Specifies the device to be used for processing. | The default is `"cuda"`. If a GPU is unavailable, it automatically switches to `"cpu"`. |
| `configs` | `dict` | Used to set more detailed parameters for module processing. | Refer to [Model Detailed Config](#model-config) for details. |
| `split_text_across_cells` | `bool` | Specifies whether text lines detected across multiple table cells are split at cell boundaries before recognition. | Default is `False`. In the CLI, enable it with `--split_text_across_cells`. |
| `ignore_ruby` | `bool` | Specifies whether to exclude ruby (furigana) text from the output. | Default is `False`. |
| `ruby_threshold` | `float` | Specifies the threshold for ruby detection as a ratio to the median line height. Text consisting solely of hiragana or katakana below this threshold is identified as ruby. | Default is `0.5`. Only effective when `ignore_ruby=True`. |
| `enable_dewarp` | `bool` | Specifies whether to run the geometric correction (dewarping) as a preprocessing step. | Default is `False`. See [Using the Geometric Correction](#dewarper). |
| `dewarp_coordinate` | `str` | Coordinates of the output with the geometric correction. (`dewarped` \| `photo`) | Default is `"dewarped"` (the dewarped image). |

The results of DocumentAnalyzer can be exported in the following formats:

| Method | Output Format |
| :--- | :--- |
| `to_json()` | JSON format (\*.json) |
| `to_html()` | HTML format (\*.html) |
| `to_csv()` | Comma-separated CSV format (\*.csv) |
| `to_markdown()` | Markdown format (\*.md) |

## Using AI-OCR Only

AI-OCR performs text detection and then executes recognition processing on the detected text to return the position (location) of the characters within the image and the reading result.

Following 2 models are utilized in the module:

- Text Recognizer
- Text Detector

<!--codeinclude-->
[demo/simple_ocr.py](../demo/simple_ocr.py)
<!--/codeinclude-->

| Option Name | Type | Description | Notes |
| :--- | :--- | :--- | :--- |
| `visualize` | `bool` | Specifies whether to visualize the processing results. | We recommend `False` if not for debugging. If `True`, the OCR results are returned as the 2nd return value. If `False`, `None` is returned. |
| `device` | `str` | Specifies the device to be used for processing. | The default is `"cuda"`. If a GPU is unavailable, it automatically switches to `"cpu"`. |
| `configs` | `dict` | Used to set more detailed parameters for module processing. | Refer to [Model Detailed Config](#model-config) for details. |

The results of OCR processing support export in JSON format (`to_json()`) only.

## Using Layout Analyzer only

The `LayoutAnalyzer` performs text detection, followed by AI-based paragraph, figure/table detection, and table structure analysis. It analyzes the layout structure within the document.

Following 2 models are utilized in the module:

- Layout Parser
- Table Structure Recognizer

<!--codeinclude-->
[demo/simple_layout.py](../demo/simple_layout.py)
<!--/codeinclude-->

| Option Name | Type | Description | Notes |
| :--- | :--- | :--- | :--- |
| `visualize` | `bool` | Specifies whether to visualize the processing results. | We recommend `False` if not for debugging. If `True`, the layout analysis results as the 2nd return value. If `False`, `None` is returned. |
| `device` | `str` | Specifies the device to be used for processing. | The default is `"cuda"`. If a GPU is unavailable, it automatically switches to `"cpu"`. |
| `configs` | `dict` | Used to set more detailed parameters for module processing. | Refer to [Model Detailed Config](#model-config) for details. |

The results of LayoutAnalyzer processing support export only in JSON format (to_json()).

## Using the Geometric Correction (Dewarper) {: #dewarper}

Corrects the curvature, curl, tilt and keystone distortion of photographed document images.

### Within the Document Analyzer

With `enable_dewarp=True`, the geometric correction runs as a preprocessing step of the analysis. Pages whose correction is judged to have failed are analyzed without it and `results.preprocess.dewarp.status` is `"rejected"`.

The default model (`pagenet_v2`) finds every page in the image (both pages of a spread, business cards or receipts side by side, ...). Flat pages such as scans and PDFs are not unwarped through the grid, only rotated level and cropped (`flat` / `rotation` in the results). To analyze them all, use `analyzer.analyze_pages(img)`: it returns one `(results, ocr_vis, layout_vis)` per page, left to right then top to bottom. `analyzer(img)` analyzes the first page only. To dewarp the image as one page, pass `configs={"preprocess": {"dewarper": {"model_name": "uvdoc_v1"}}}`.

<!--codeinclude-->
[demo/simple_dewarp.py](../demo/simple_dewarp.py)
<!--/codeinclude-->

| Attribute | Description |
| :--- | :--- |
| `results.preprocess.dewarp` | Outcome of the correction (`status`, `reasons`, `coordinate`, `size`, ...). See the geometric correction section of [CLI Usage](cli.en.md). |
| `analyzer.processed_img` | The image analyzed: the dewarped image when `dewarp_coordinate="dewarped"` and the correction succeeded. |
| `analyzer.processed_imgs` | With `analyze_pages`, the image each page's results refer to. |
| `analyzer.preprocessor.dewarper.last_dewarped_imgs` | `pagenet_v2` / `pagenet_v1` only. The dewarped image of each page of the last call. |
| `analyzer.preprocessor.dewarper.last_dewarped_img` | The dewarped image of the last call (`numpy.ndarray`, BGR); `None` when the correction failed. |
| `analyzer.preprocessor.dewarper.visualize(img)` | Returns the estimated correction of the last call (`pagenet_v2` / `pagenet_v1`: the grids of the pages found and the parts dewarped; `uvdoc_v1`: paper region and grid) drawn on its input image `img`. |

With `dewarp_coordinate="photo"`, the results are mapped back to the coordinates of the input image: every element gets a curved `polygon` on the input image and `box` becomes its bounding box.

### Getting the Dewarped Image

The dewarped image is obtained in either of the following ways. When the correction is judged to have failed (`status == "rejected"`) there is no dewarped image.

```python
import cv2

from yomitoku import DocumentAnalyzer, Dewarper
from yomitoku.data.functions import load_image

img = load_image("static/in/gallery4.jpg")[0]

# 1. The image corrected by the preprocessing of the Document Analyzer
analyzer = DocumentAnalyzer(device="cuda", enable_dewarp=True)
results, _, _ = analyzer(img)
if results.preprocess.dewarp.status == "ok":
    dewarped_img = analyzer.preprocessor.dewarper.last_dewarped_img  # the dewarped image, whatever dewarp_coordinate
    # with dewarp_coordinate="dewarped" (default), analyzer.processed_img (the image analyzed) is the dewarped image too
    cv2.imwrite("dewarped.jpg", dewarped_img)

# 2. The Dewarper alone: the 2nd return value is the dewarped image (the input image itself when rejected)
dewarper = Dewarper(device="cuda")
dewarp_results, dewarped_img = dewarper(img)
if dewarp_results.status == "ok":
    cv2.imwrite("dewarped.jpg", dewarped_img)
```

The size of the dewarped image is also recorded in `results.preprocess.dewarp.size` (`[width, height]`).

### Using the Dewarper alone

<!--codeinclude-->
[demo/simple_dewarper.py](../demo/simple_dewarper.py)
<!--/codeinclude-->

`Dewarper` returns `(results, image)`: the dewarped image when the correction succeeded, the input image unchanged when it was judged to have failed.

| Option Name | Type | Description | Notes |
| :--- | :--- | :--- | :--- |
| `device` | `str` | Specifies the device to be used for processing. (`cuda` \| `cpu` \| `mps`) | The default is `"cuda"`. |
| `path_cfg` | `str` | Path to a YAML file with the post-processing parameters and the failure-check thresholds. | |

In the `configs` of `DocumentAnalyzer`, the same parameters go under `{"preprocess": {"dewarper": {...}}}` (the model is chosen with `model_name`: `pagenet_v2` / `pagenet_v1` / `uvdoc_v1`).

### Using the PageDewarper alone

<!--codeinclude-->
[demo/simple_page_dewarper.py](../demo/simple_page_dewarper.py)
<!--/codeinclude-->

`PageDewarper` returns one `(results, dewarped image)` per page found in the image, left to right then top to bottom. When no page is found it returns a single pair of a `"rejected"` result and the input image. Its options are those of `Dewarper`.

## Model Detailed Config {:#model-config}

By providing a config, you can adjust the behavior in greater detail.
The following parameters can be set for the model:

| Option Name | Type | Description |
| :--- | :--- | :--- |
| `model_name` | `str` | Specifies the model name to be used. |
| `path_cfg` | `str` | Inputs the path to the config file containing the hyperparameters. |
| `device` | `str` | Specifies the device to be used for inference. (Allowed Values: `cuda` \| `cpu` \| `mps`) |
| `visualize` | `bool` | Specifies whether to perform visualization. |
| `from_pretrained` | `bool` | Specifies whether to use a Pretrained Model (a previously trained model). |
| `infer_onnx` | `bool` | Specifies whether to use ONNX Runtime instead of PyTorch for inference. |
| `repetition_stop` | `bool` | (Text recognition only) Whether to detect and stop loops of repeated characters or strings. If omitted, the model config value (default: `True`) is used. |
| `rec_orientation_fallback` | `bool` | (Text recognition only) Whether to re-recognize low-confidence lines rotated by 180 degrees. If omitted, the model config value (default: `False`) is used. |
| `rec_orientation_fallback_thresh` | `float` | (Text recognition only) The confidence threshold for triggering the orientation fallback. If omitted, the model config value (default: `0.75`) is used. |
| `mps_split_decode` | `bool` | (Text recognition only) Opt-in mode for Apple Silicon MPS (`device="mps"` with PyTorch inference, default: `False`). When `True`, runs the image encoder on MPS under `float16` autocast and runs autoregressive decoding on the CPU in `float32`. Ignored on non-MPS devices or with `infer_onnx=True`. |

### Supported Model Names (`model_name`)

| Model Type | Model Name |
| :--- | :--- |
| `TextRecognizer` | `"parseq-large-v4_1"` (default), `"parseq-tiny-dynw-v4"` (lite), `"parseq"`, `"parseqv2"`, `"parseq-small"`, `"parseq-tiny"` |
| `TextDetector` | `"dbnetv2_1"` (default), `"dbnet"`, `"dbnetv2"` |
| `LayoutParser` | `"rtdetrv2"` |
| `TableStructureRecognizer` | `"rtdetrv2"` |
| `Dewarper` | `"uvdoc_v1"` |

`"parseq-tiny-dynw-v4"` is the recognizer used by the CLI `--lite` option. It is
a dynamic-width model, so it should be combined with `dynamic_width=True` and
`batch_bucketing=True` for fast inference:

```python
from yomitoku import DocumentAnalyzer

configs = {
    "ocr": {
        "text_recognizer": {
            "model_name": "parseq-tiny-dynw-v4",
            "dynamic_width": True,
            "batch_bucketing": True,
        },
    },
}
DocumentAnalyzer(configs=configs)
```

### How to Write Config

The config is provided in dictionary format. By using a config, you can execute processing on different devices for each model and set detailed parameters.

For example, the following config allows the OCR processing to run on a GPU, while the layout analysis is performed on a CPU:

```python
from yomitoku import DocumentAnalyzer

if __name__ == "__main__":
    configs = {
        "ocr": {
            "text_detector": {
                "device": "cuda",
            },
            "text_recognizer": {
                "device": "cuda",
            },
        },
        "layout_analyzer": {
            "layout_parser": {
                "device": "cpu",
            },
            "table_structure_recognizer": {
                "device": "cpu",
            },
        },
    }

    DocumentAnalyzer(configs=configs)
```

## Defining Parameters in an YAML File

By providing the path to a YAML file in the config, you can adjust detailed parameters for inference. Examples of YAML files can be found in the `configs` directory within the repository.
While the model's network parameters cannot be modified, certain aspects like post-processing parameters and input image size can be adjusted. Refer to [Model Config](configuration.en.md) for configurable parameters.

For the precedence of arguments, YAML and model defaults, and where to specify settings for each usage, see [How to Configure](configuration.md#how-to-configure).

For instance, you can define post-processing thresholds for the Text Detector in a YAML file and set its path in the config. The config file does not need to include all parameters; you only need to specify the parameters that require changes.

```text_detector.yaml
post_process:
  thresh: 0.1
  unclip_ratio: 2.5
```

The path to the YAML file can be stored in the Config, as follows:

<!--codeinclude-->
[demo/setting_document_anaysis.py](../demo/setting_document_anaysis.py)
<!--/codeinclude-->
