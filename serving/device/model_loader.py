# device/model_loader.py
import gc
import importlib
import re
import torch

from fmtk.pipeline import Pipeline
from fmtk.logger import Logger
from device.config import DEVICE, DECODERS, ADAPTERS

# Backbone and decoder classes are imported inside the branch that uses them,
# not here. Importing every backbone pulls in transformers, torch_ecg, pandas
# and scipy (~370 MB of host RAM per process). In process-isolation mode each
# task process imports this module only to build one decoder, and with spawn
# nothing is shared, so N task processes paid N times for code they never ran.


_SYNTHETIC_APP_RE = re.compile(r"^(?P<base>.+)__app\d+$")

# The module each _build_pipeline branch imports, by backbone-name prefix.
# load_models imports it before starting the load_backbone timer, so that
# section times reading the weights and moving them to the device, not the
# Python import. Keep in sync with _build_pipeline; a name missing here still
# works, it just imports inside the timer.
_BACKBONE_MODULES = (
    ("moment",                  "fmtk.components.backbones.moment"),
    ("chronos",                 "fmtk.components.backbones.chronos"),
    ("papagei",                 "fmtk.components.backbones.papagei"),
    ("dino",                    "fmtk.components.backbones.dinov2"),
    ("swin",                    "fmtk.components.backbones.swin"),
    ("mae",                     "fmtk.components.backbones.mae"),
    ("vgg",                     "fmtk.components.backbones.vgg"),
    ("resnet",                  "fmtk.components.backbones.resnet"),
    ("qwen-",                   "fmtk.components.backbones.qwen"),
    ("qwen2.5-",                "fmtk.components.backbones.qwen_vllm"),
    ("qwen2-vl-",               "fmtk.components.backbones.qwen2_vl_vllm"),
    ("phi3-",                   "fmtk.components.backbones.phi3_vllm"),
    ("phi-3.5-vision-instruct", "fmtk.components.backbones.phi"),
    ("llama-",                  "fmtk.components.backbones.llama"),
    ("mistral-",                "fmtk.components.backbones.mistral"),
)


def _import_backbone_module(backbone: str) -> None:
    """Import the module _build_pipeline will use for this backbone.

    Still lazy: one module, and only in processes that load a backbone
    (process-isolation task processes never call load_models)."""
    for prefix, module in _BACKBONE_MODULES:
        if backbone.startswith(prefix):
            importlib.import_module(module)
            return


def _resolve_decoder_lookup_task(task: str, base_task: str | None = None) -> str:
    """Map synthetic logical app ids back to the trained decoder config name."""
    if base_task:
        return base_task
    match = _SYNTHETIC_APP_RE.match(task)
    if match:
        return match.group("base")
    return task


def _build_pipeline(backbone: str, device, logger: Logger | None, model_config: dict | None = None) -> Pipeline:
    """Instantiate and return a Pipeline. Logger is passed in so Pipeline.add_decoder,
    forward, etc. all record into the same Logger automatically."""
    if backbone in ("momentlarge", "momentbase", "momentsmall"):
        from fmtk.components.backbones.moment import MomentModel
        return Pipeline(MomentModel(device, backbone.replace("moment", "")), logger=logger)
    elif backbone in ("chronostiny", "chronosmini", "chronossmall", "chronosbase", "chronoslarge"):
        from fmtk.components.backbones.chronos import ChronosModel
        return Pipeline(ChronosModel(device, backbone.replace("chronos", "")), logger=logger)
    elif backbone == "papageis":
        from fmtk.components.backbones.papagei import PapageiModel
        cfg = {"in_channels": 1, "base_filters": 32, "kernel_size": 3, "stride": 2,
               "groups": 1, "n_block": 18, "n_classes": 512, "n_experts": 3}
        return Pipeline(PapageiModel(device, "papagei_s", model_config=cfg), logger=logger)
    elif backbone == "papageip":
        from fmtk.components.backbones.papagei import PapageiModel
        cfg = {"in_channels": 1, "base_filters": 32, "kernel_size": 3, "stride": 2,
               "groups": 1, "n_block": 18, "n_classes": 512}
        return Pipeline(PapageiModel(device, "papagei_p", model_config=cfg), logger=logger)
    elif backbone == "papageissvri":
        from fmtk.components.backbones.papagei import PapageiModel
        cfg = {"in_channels": 1, "base_filters": 32, "kernel_size": 3, "stride": 2,
               "groups": 1, "n_block": 18, "n_classes": 512}
        return Pipeline(PapageiModel(device, "papagei_s_svri", model_config=cfg), logger=logger)
    elif backbone in ("dinosmall", "dinobase", "dinolarge", "dinogiant",
                       "dinosmall-patch", "dinobase-patch", "dinolarge-patch", "dinogiant-patch"):
        from fmtk.components.backbones.dinov2 import DinoV2Model
        size = backbone.replace("dino", "").replace("-patch", "")  # small, base, large, giant
        cfg = model_config or {}
        cfg.setdefault("return_all_tokens", True)
        return Pipeline(DinoV2Model(device, size, model_config=cfg), logger=logger)
    elif backbone in ("swintiny", "swinsmall", "swinbase", "swinlarge"):
        from fmtk.components.backbones.swin import SwinModel
        size = backbone.replace("swin", "")  # tiny, small, base, large
        return Pipeline(SwinModel(device, size, model_config=model_config or {}), logger=logger)
    elif backbone in ("maebase", "maelarge", "maehuge"):
        from fmtk.components.backbones.mae import MAEModel
        size = backbone.replace("mae", "")  # base, large, huge
        return Pipeline(MAEModel(device, size, model_config=model_config or {}), logger=logger)
    elif backbone in ("vgg11", "vgg13", "vgg16", "vgg19"):
        from fmtk.components.backbones.vgg import VGGModel
        return Pipeline(VGGModel(device, backbone, model_config=model_config or {}), logger=logger)
    elif backbone in ("resnet18", "resnet34", "resnet50", "resnet101"):
        from fmtk.components.backbones.resnet import ResNetVisionModel
        return Pipeline(ResNetVisionModel(device, backbone, model_config=model_config or {}), logger=logger)
    elif backbone in ("qwen-2B", "qwen-3B", "qwen-7B"):
        from fmtk.components.backbones.qwen import QwenModel
        return Pipeline(QwenModel(device, backbone, model_config=model_config), logger=logger)
    elif backbone in ("phi3-mini", "phi3-small", "phi3-medium"):
        from fmtk.components.backbones.phi3_vllm import Phi3VLLMModel
        return Pipeline(Phi3VLLMModel(device, backbone, model_config=model_config), logger=logger)
    elif backbone == "phi-3.5-vision-instruct":
        from fmtk.components.backbones.phi import PhiModel
        return Pipeline(PhiModel(device, backbone, model_config=model_config), logger=logger)
    elif backbone in ("qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b"):
        from fmtk.components.backbones.qwen_vllm import QwenVLLMModel
        return Pipeline(QwenVLLMModel(device, backbone, model_config=model_config, async_only=True), logger=logger)
    elif backbone in ("qwen2-vl-2b", "qwen2-vl-7b"):
        # VLM on vLLM with per-request multi-LoRA. Distinct from the "qwen-2B"
        # entry above, which is the HF-transformers QwenModel used by the
        # PyTorch runtime; this one needs VLLMRuntime.
        from fmtk.components.backbones.qwen2_vl_vllm import Qwen2VLVLLMModel
        return Pipeline(Qwen2VLVLLMModel(device, backbone, model_config=model_config, async_only=True), logger=logger)
    elif backbone in ("llama-3.1-8b", "llama-3.2-3b", "llama-3.2-1b"):
        from fmtk.components.backbones.llama import LlamaModel
        return Pipeline(LlamaModel(device, backbone, model_config=model_config), logger=logger)
    elif backbone in ("mistral-7b", "mistral-nemo"):
        from fmtk.components.backbones.mistral import MistralModel
        return Pipeline(MistralModel(device, backbone, model_config=model_config), logger=logger)
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")


def _build_adapter_cfg(adapter_type: str):
    """Return the peft LoraConfig instance for a given adapter type."""
    from peft import LoraConfig
    cfg = ADAPTERS[adapter_type]['adapter_config']
    return LoraConfig(**cfg)


def _build_decoder(backbone: str, task: str, dtype: str, device, base_task: str | None = None):
    lookup_task = _resolve_decoder_lookup_task(task, base_task=base_task)
    if dtype == "regression":
        from fmtk.components.decoders.regression.mlp import MLPDecoder as RegressionMLP
        cfg = DECODERS[f"mlp_{backbone}_regression"]["decoder_config"]["cfg"]
        return RegressionMLP(device=device, cfg=cfg)
    elif dtype == "classification":
        from fmtk.components.decoders.classification.mlp import MLPDecoder as ClassificationMLP
        cfg = DECODERS[f"mlp_{backbone}_{lookup_task}"]["decoder_config"]["cfg"]
        return ClassificationMLP(device=device, cfg=cfg)
    elif dtype == "linear_classification":
        from fmtk.components.decoders.classification.linear import LinearDecoder as ClassificationLinear
        cfg = DECODERS[f"linear_{backbone}_{lookup_task}"]["decoder_config"]["cfg"]
        return ClassificationLinear(device=device, cfg=cfg)
    elif dtype == "forecasting":
        from fmtk.components.decoders.forecasting.mlp import MLPDecoder as ForecastingMLP
        cfg = DECODERS[f"mlp_{backbone}_forecasting"]["decoder_config"]["cfg"]
        return ForecastingMLP(device=device, cfg=cfg)
    elif dtype == "monocular":
        from fmtk.components.decoders.regression.monocular_depth import MonocularDepthDecoder
        bb = backbone.replace("-patch", "")
        cfg = DECODERS[f"monodepth_{bb}"]["decoder_config"]["cfg"]
        return MonocularDepthDecoder(device=device, cfg=cfg)
    elif dtype == "linear_seg":
        from fmtk.components.decoders.segmentation.LinearSemanticSegmenter import LinearSemanticSegmenter
        bb = backbone.replace("-patch", "")
        cfg = DECODERS[f"linseg_{bb}_{lookup_task}"]["decoder_config"]["cfg"]
        return LinearSemanticSegmenter(device=device, cfg=cfg)
    else:
        raise ValueError(f"Unknown decoder type: {dtype}")


class ModelLoader:
    """
    Loads backbone + decoders onto a device. Accepts a Logger in __init__ so
    all operations (load_backbone, add_decoder, load_decoder) record into the
    same Logger automatically via the Pipeline. No manual measure() wrappers
    needed here — Pipeline.add_decoder already handles them.
    """

    def __init__(self, device=None, logger: Logger | None = None):
        self.device        = device or DEVICE
        self.logger        = logger   # shared Logger; None = no measurement
        self.pipeline: Pipeline | None = None
        self.decoders: dict[str, str] = {}
        self.adapters: dict[str, str] = {}  # task -> adapter_name (or None if no adapter)
        self.backbone_name: str | None = None
        self._loaded       = False

    def _op_logger(self) -> Logger:
        """Create a fresh Logger for one operation. Pipeline will record into it,
        and we copy records into self.logger (the runtime's shared logger) after."""
        return Logger(self.device, "deployment")

    def _merge(self, op_logger: Logger):
        """Copy op_logger records into the shared runtime logger (if set)."""
        if self.logger is not None:
            self.logger.records.extend(op_logger.records)

    def load_models(self, backbone: str, task_specs: list, model_config: dict | None = None) -> Logger:
        """Load backbone + task components. Each spec may have decoder and/or adapter fields.

        Decoder-only spec:  {"task": "ecgclass", "type": "classification", "path": "..."}
        Adapter-only spec:  {"task": "ecgclass", "adapter": "lora", "path": "..."}
        Both:               {"task": "ecgclass", "type": "classification", "path": "...", "adapter": "lora"}
        """
        op_log = self._op_logger()
        print(f"[ModelLoader] Loading backbone: {backbone}")
        _import_backbone_module(backbone)  # outside the timer
        with op_log.measure("load_backbone", device=self.device):
            self.pipeline = _build_pipeline(backbone, self.device, op_log, model_config=model_config)
        self.backbone_name = backbone
        self.decoders = {}
        self.adapters = {}
        self.pipeline.logger = op_log
        for spec in task_specs:
            task, path = spec["task"], spec["path"]
            base_task = spec.get("base_task", task)
            dtype = spec.get("type")
            adapter_type = spec.get("adapter")
            print(f"[ModelLoader] Loading task: {task} (decoder={dtype}, adapter={adapter_type}) from {path}")
            if dtype:
                decoder_obj = _build_decoder(backbone, task, dtype, self.device, base_task=base_task)
                self.decoders[task] = self.pipeline.add_decoder(decoder_obj, load=True, train=False, path=path)
            if adapter_type:
                peft_cfg = _build_adapter_cfg(adapter_type)
                self.adapters[task] = self.pipeline.add_adapter(peft_cfg, load=True, train=False, path=path)
        self.pipeline.logger = self.logger
        self._loaded = True
        self._set_eval_mode()
        print(f"[ModelLoader] Loaded {self.pipeline.model_instance.__class__.__name__} "
              f"with {len(self.decoders)} decoder(s), {sum(v is not None for v in self.adapters.values())} adapter(s).")
        self._merge(op_log)
        return op_log

    def _set_eval_mode(self):
        """Put backbone + all loaded decoders in eval mode.

        Required so layers with train/eval-dependent behavior (BatchNorm1d,
        Dropout, etc.) don't crash on batch_size=1 requests. BatchNorm raises
        "Expected more than 1 value per channel when training" for a size-1
        batch when left in train mode. The runtime never re-enables train mode.
        """
        if self.pipeline is None:
            return
        self.pipeline.set_eval_mode()
        for decoder_name in self.decoders.values():
            decoder_obj = self.pipeline.decoders.get(decoder_name)
            if decoder_obj is not None and hasattr(decoder_obj, "model"):
                decoder_obj.model.eval()

    def add_decoder(self, decoder_specs: list) -> Logger:
        if not self._loaded or self.pipeline is None:
            raise RuntimeError("No backbone loaded. Call load_models() first.")
        op_log = self._op_logger()
        self.pipeline.logger = op_log
        for dec in decoder_specs:
            task, dtype, path = dec["task"], dec["type"], dec["path"]
            base_task = dec.get("base_task", task)
            print(f"[ModelLoader] Hot-adding decoder: {task} ({dtype}) from {path}")
            decoder_obj = _build_decoder(
                self.backbone_name, task, dtype, self.device, base_task=base_task
            )
            self.decoders[task] = self.pipeline.add_decoder(decoder_obj, load=True, train=False, path=path)
        self.pipeline.logger = self.logger
        self._set_eval_mode()
        print(f"[ModelLoader] Hot-added {len(decoder_specs)} decoder(s). Total: {len(self.decoders)}")
        self._merge(op_log)
        return op_log

    def add_adapter(self, adapter_specs: list) -> Logger:
        """Hot-add adapters (LoRA) to the loaded backbone.

        Each spec: {"task": "ecgclass", "adapter": "lora", "path": "ecgclass_momentbase_mlp_lora"}
        """
        if not self._loaded or self.pipeline is None:
            raise RuntimeError("No backbone loaded. Call load_models() first.")
        op_log = self._op_logger()
        self.pipeline.logger = op_log
        for spec in adapter_specs:
            task, adapter_type, path = spec["task"], spec["adapter"], spec["path"]
            print(f"[ModelLoader] Hot-adding adapter: {task} ({adapter_type}) from {path}")
            peft_cfg = _build_adapter_cfg(adapter_type)
            self.adapters[task] = self.pipeline.add_adapter(peft_cfg, load=True, train=False, path=path)
        self.pipeline.logger = self.logger
        print(f"[ModelLoader] Hot-added {len(adapter_specs)} adapter(s). Total adapters: "
              f"{sum(v is not None for v in self.adapters.values())}")
        self._merge(op_log)
        return op_log

    def remove_decoder(self, task_names: list) -> Logger:
        """Remove decoders for the given tasks and free their GPU memory."""
        op_log = self._op_logger()
        removed = []
        for task in task_names:
            decoder_name = self.decoders.pop(task, None)
            if decoder_name is not None and self.pipeline is not None:
                decoder_obj = self.pipeline.decoders.pop(decoder_name, None)
                if decoder_obj is not None:
                    if hasattr(decoder_obj, "model") and decoder_obj.model is not None:
                        del decoder_obj.model
                    del decoder_obj
                removed.append(task)
        if removed:
            torch.cuda.empty_cache()
            gc.collect()
        print(f"[ModelLoader] Removed {len(removed)} decoder(s): {removed}. "
              f"Remaining: {len(self.decoders)}")
        self._merge(op_log)
        return op_log

    def swap_backbone(self, backbone: str, task_specs: list) -> Logger:
        if self.pipeline is not None:
            print(f"[ModelLoader] Releasing '{self.backbone_name}' from GPU memory...")
            del self.pipeline
            self.pipeline = None
        self.decoders = {}
        self.adapters = {}
        self._loaded = False
        self.backbone_name = None
        torch.cuda.empty_cache()
        gc.collect()
        print("[ModelLoader] GPU memory released. Loading new backbone...")
        return self.load_models(backbone, task_specs)
