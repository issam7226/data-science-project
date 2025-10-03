import numpy as np

def func_t(t):
    return t

def func_t_squared(t):
    return t ** 2

def func_sin_t(t, period):
    return np.sin(2 * np.pi * t / period)

def func_cos_t(t, period):
    return np.cos(2 * np.pi * t / period)
