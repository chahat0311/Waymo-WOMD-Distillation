"""YAML config with dotted CLI overrides:  --config configs/default.yaml --set train.epochs=5"""
import argparse
import copy
import os
import yaml


class Cfg(dict):
    """dict with attribute access (recursive)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) and not isinstance(v, Cfg) else v

    def __setattr__(self, k, v):
        self[k] = v


def _set(d, dotted, raw):
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    v = yaml.safe_load(raw)
    if isinstance(v, str):                      # YAML reads "1e-3" as a string
        try:
            v = float(v)
        except ValueError:
            pass
    d[keys[-1]] = v


def load(path="configs/default.yaml", overrides=()):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = copy.deepcopy(cfg)
    for o in overrides or ():
        k, v = o.split("=", 1)
        _set(cfg, k, v)
    return Cfg(cfg)


def parser(desc=""):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. train.epochs=5")
    return p


def from_args(args):
    cfg = load(args.config, args.set)
    for k in ("processed", "embeddings", "runs", "results"):
        os.makedirs(cfg["paths"][k], exist_ok=True)
    return cfg
