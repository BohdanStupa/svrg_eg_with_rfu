from abc import ABC, abstractmethod

import numpy as np


class Scheduler(ABC):

    def __init__(self, name: str) -> None:
        self._name = name

    @abstractmethod
    def get_next_N_k(self, k: int) -> int:
        raise NotImplementedError
    
    def get_name(self) -> str:
        return self._name
    

class SqrtScheduler(Scheduler):

    def __init__(self, name: str | None = None) -> None:
        name = f"Sqrt(k)" if name is None else name
        super().__init__(name)

    def get_next_N_k(self, k: int) -> int:
        return max(1, int(np.ceil(np.sqrt(k))))


class ConstantScheduler(Scheduler):

    def __init__(self, N: int) -> None:
        name = f"Const - {N}"
        super().__init__(name)
        self._N_const = N
    
    def get_next_N_k(self, _: int) -> int:
        return self._N_const
    
    
class LinearDecayScheduler(Scheduler):

    def __init__(self, min_N: int, start_from: int) -> None:
        name = f"Linear decay from {start_from} to {min_N}"
        super().__init__(name)
        self._min_N = min_N
        self._start_from = start_from

    def get_next_N_k(self, k: int) -> int:
        return max( self._min_N,  self._start_from - 1 * k)
    

class StepSizeSeq(ABC):
    
    def __init__(self, name: str) -> None:
        self._name = name

    @abstractmethod
    def get_next_step_size(self, k: int) -> int:
        raise NotImplementedError

    def get_name(self) -> str:
        return self._name
    

class ConstantStepSizeSeq(StepSizeSeq):
    
    def __init__(self, step_size: float | None = None) -> None:
        name = f"Const - [{step_size:.3f}]" if step_size is not None else "Const"
        super().__init__(name)
        self._step_size = step_size      

    def get_next_step_size(self, _: int) -> int:
        return self._step_size
    
    def set_step_size(self, step_size: float) -> None:
        self._step_size = step_size
    

class PolynomialStepSizeSeq(StepSizeSeq):
    
    def __init__(self,  s: float) -> None:
        name = f"Polynomial with s={s}"
        super().__init__(name)
        self._s = s
        self._shift: float | None = None

    def get_next_step_size(self, k: int) -> int:
        if self._shift is None:
            raise RuntimeError
        
        _k = float(k)
        return 1. / (_k + self._shift) ** self._s
    
    def set_shift(self, bar_tau: float) -> None:
        self._shift = np.emath.logn((bar_tau * 9.5) / 10., self._s)
    

class LogDecayStepSizeSeq(StepSizeSeq):
    
    def __init__(self, s: float) -> None:
        name = f"Log decay with s={s}"
        super().__init__(name)
        self._s = s
        self._upper: float | None = None 

    def get_next_step_size(self, k: int) -> int:
        if self._upper is None:
            raise RuntimeError
        
        _k = float(k)
        _kk = _k + 1. # k is from 1,...N, log at 1 is undefned, so add one to get 2
        _step_size = 1 / (np.sqrt(_k) * np.log(_kk)) 
        return min(_step_size, self._upper)
    
    def set_upper(self, bar_tau: float) -> None:
        self._shift = np.emath.logn((bar_tau * 9.5) / 10., self._s)


class ChakarbotyNedicStepSizeSeq(StepSizeSeq):

    def __init__(self, bar_a: float = 0.3) -> None:
        name = "Chakarboty Nedic sequence"
        super().__init__(name)
        self._bar_a = bar_a
        self._upper: float | None = None

    def get_next_step_size(self, k: int) -> int:
        if self._upper is None:
            raise RuntimeError
        return min(self._upper, self._bar_a / np.sqrt(float(k)))
    
    def set_upper(self, L_F: float) -> None:
        self._upper =  3.0 / (2.0 * np.sqrt(5.0) * L_F)

