import re
import yaml

config = {}

_VALID_IMG_SIZES = {224, 384, 512}
_VALID_GS_EXPORT = {"splat", "ply"}
_VALID_GS_PRECISION = {"fp16", "fp32"}


def _validate_config(cfg):
    dataset_cfg = cfg.get("dataset", {})
    img_size = int(dataset_cfg.get("img_size", 512))
    if img_size not in _VALID_IMG_SIZES:
        raise ValueError(f"dataset.img_size must be one of {_VALID_IMG_SIZES}, got {img_size}")

    gs_cfg = cfg.get("gaussian_mapping", {})
    if not gs_cfg:
        return
    export_format = str(gs_cfg.get("export_format", "splat")).lower()
    if export_format not in _VALID_GS_EXPORT:
        raise ValueError(
            f"gaussian_mapping.export_format must be one of {_VALID_GS_EXPORT}, got {export_format}"
        )
    precision = str(gs_cfg.get("mixed_precision", "fp16")).lower()
    if precision not in _VALID_GS_PRECISION:
        raise ValueError(
            f"gaussian_mapping.mixed_precision must be one of {_VALID_GS_PRECISION}, got {precision}"
        )


def load_config(path="config/base.yaml", is_parent=False):
    # from https://stackoverflow.com/questions/30458977/yaml-loads-5e-6-as-string-and-not-a-number
    loader = yaml.SafeLoader
    loader.add_implicit_resolver(
        "tag:yaml.org,2002:float",
        re.compile(
            """^(?:
                [-+]?(?:[0-9][0-9_]*)\\.[0-9_]*(?:[eE][-+]?[0-9]+)?
                |[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)
                |\\.[0-9_]+(?:[eE][-+][0-9]+)?
                |[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\\.[0-9_]*
                |[-+]?\\.(?:inf|Inf|INF)
                |\\.(?:nan|NaN|NAN))$""",
            re.X,
        ),
        list("-+0123456789."),
    )

    with open(path, "r") as f:
        cfg = yaml.load(f, Loader=loader)
    inherit = cfg.get("inherit")
    if inherit is not None:
        cfg_parent = load_config(inherit, is_parent=True)
    else:
        cfg_parent = dict()
    cfg = merge_config(cfg_parent, cfg)
    if is_parent:
        return cfg

    _validate_config(cfg)
    # update the global config only once at the child node
    set_global_config(cfg)


def merge_config(dict1, dict2):
    for k, v in dict2.items():
        if k not in dict1:
            dict1[k] = dict()
        if isinstance(v, dict):
            merge_config(dict1[k], v)
        else:
            dict1[k] = v
    return dict1


def set_global_config(cfg):
    global config
    config.update(cfg)
    return config
