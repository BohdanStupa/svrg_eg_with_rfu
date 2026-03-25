from __future__ import annotations

from dataclasses import dataclass, field

from src.alg_utils import *

LW = 2.0
p = 0.09

def _label(alg_name: str, step_type: str, rfu_scheduler: str, averaging: str) -> str:
    return (
        f"{alg_name} | step type={step_type} | RFU N_k={rfu_scheduler} | avg={averaging}"
    )


@dataclass(frozen=True, slots=True)
class AlgSettings:
    # Alg general settings
    alg_name: str
    averaging: str
    color: str

    step_size_seq: StepSizeSeq
    rfu_scheduler: Scheduler

    # Fields with defaults
    beta: float = 1.0
    linestyle: str = "-"
    marker: str = ""
    lw: float = LW

    label: str = field(default="", init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "label",
            _label(self.alg_name, self.step_size_seq.get_name(), self.rfu_scheduler.get_name(), self.averaging),
        )  # Workaround about frozen dataclass object, otherwise cannot assign to the field


@dataclass(frozen=True, slots=True)
class SrvgEgRfuSettings(AlgSettings):
    p: float = p
    alpha: float = 1 - p
    gamma: float = 0.99
    s: float = 0.95


_N_CONST = 10


our_alg_name = "SVRG-EG-RFU (ours)"
SVRG_VARIANTS = [
    SrvgEgRfuSettings(
        alg_name=our_alg_name,
        averaging="uniform",
        color="red",
        step_size_seq=PolynomialStepSizeSeq(s=0.51),
        rfu_scheduler=ConstantScheduler(_N_CONST),
    ),
    SrvgEgRfuSettings(
        alg_name=our_alg_name,
        averaging="uniform",
        color="black",
        step_size_seq=PolynomialStepSizeSeq(s=0.51),
        rfu_scheduler=SqrtScheduler(),
    ),
    SrvgEgRfuSettings(
        alg_name=our_alg_name,
        averaging="uniform",
        color="green",
        step_size_seq=PolynomialStepSizeSeq(s=0.8),
        rfu_scheduler=ConstantScheduler(_N_CONST),
    ),
    SrvgEgRfuSettings(
        alg_name=our_alg_name,
        averaging="uniform",
        color="orange",
        step_size_seq=PolynomialStepSizeSeq(s=0.8),
        rfu_scheduler=SqrtScheduler(),
    ),
    SrvgEgRfuSettings(
        alg_name=our_alg_name,
        averaging="uniform",
        color="blue",
        step_size_seq=ConstantStepSizeSeq(),
        rfu_scheduler=ConstantScheduler(_N_CONST),
    ),
    SrvgEgRfuSettings(
        alg_name=our_alg_name,
        averaging="uniform",
        color="slategray",
        step_size_seq=ConstantStepSizeSeq(),
        rfu_scheduler=SqrtScheduler(),
    ),
]


modified_korpelevich_alg_name = "Modified Korpelevich 3.1"
VARIANTS_KORPELEVICH = [
    AlgSettings(
        alg_name=modified_korpelevich_alg_name,
        color="#1f77b4",   # strong blue
        linestyle="-",
        marker="s",
        rfu_scheduler=SqrtScheduler(),
        averaging="inv_alpha",
        step_size_seq=ChakarbotyNedicStepSizeSeq(),
    ),
    AlgSettings(
        alg_name=modified_korpelevich_alg_name,
        color="#17becf",   # cyan
        linestyle="-",
        marker="s",
        step_size_seq=ChakarbotyNedicStepSizeSeq(),
        rfu_scheduler=SqrtScheduler(),
        averaging="alpha",
    ),
    AlgSettings(
        alg_name=modified_korpelevich_alg_name,
        color="#2ca02c",   # green
        linestyle="-",
        marker="s",
        step_size_seq=ChakarbotyNedicStepSizeSeq(),
        rfu_scheduler=ConstantScheduler(_N_CONST),
        averaging="inv_alpha",
    ),
    AlgSettings(
        alg_name=modified_korpelevich_alg_name,
        color="#9467bd",   # purple
        linestyle="-",
        marker="s",
        step_size_seq=ChakarbotyNedicStepSizeSeq(),
        rfu_scheduler=ConstantScheduler(_N_CONST),
        averaging="alpha",
    ),
]


modified_popov_alg_name = "Modified Popov 6.1"
VARIANTS_POPOV = [
    AlgSettings(
        alg_name=modified_popov_alg_name,
        color="#d62728",   # red
        linestyle="-.",
        marker="v",
        step_size_seq=ChakarbotyNedicStepSizeSeq(),
        rfu_scheduler=SqrtScheduler(),
        averaging="inv_alpha",
    ),
    AlgSettings(
        alg_name=modified_popov_alg_name,
        color="#ff7f0e",   # orange
        linestyle="-.",
        marker="v",
        step_size_seq=ChakarbotyNedicStepSizeSeq(),
        rfu_scheduler=SqrtScheduler(),
        averaging="alpha",
    ),
    AlgSettings(
        alg_name=modified_popov_alg_name,
        color="#bcbd22",   # yellow-green (olive)
        linestyle="-.",
        marker="v",
        step_size_seq=ChakarbotyNedicStepSizeSeq(),
        rfu_scheduler=ConstantScheduler(_N_CONST),
        averaging="inv_alpha",
    ),
    AlgSettings(
        alg_name=modified_popov_alg_name,
        color="#8c564b",   # brown
        linestyle="-.",
        marker="v",
        step_size_seq=ChakarbotyNedicStepSizeSeq(),
        rfu_scheduler=ConstantScheduler(_N_CONST),
        averaging="alpha",
    ),
]


ALL_VARIANTS = [*SVRG_VARIANTS, *VARIANTS_KORPELEVICH, *VARIANTS_POPOV]
STYLE_BY_LABEL = {}
for _variant in ALL_VARIANTS:
    _style = dict(color=_variant.color, lw=_variant.lw, ls=_variant.linestyle, zorder=3)
    if _variant.marker:
        _style["marker"] = _variant.marker
        _style["markevery"] = 300
        _style["markersize"] = 6
    STYLE_BY_LABEL[_variant.label] = _style
