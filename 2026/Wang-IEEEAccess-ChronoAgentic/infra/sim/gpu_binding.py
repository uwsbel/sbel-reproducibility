"""Keep the controller's device selection in force while loading a generated scene."""
import sys


def protect():
    keys = (b'CUDA_VISIBLE_DEVICES', b'CHRONO_AGENTIC_GPU')

    def check(event, args):
        if event in ('os.putenv', 'os.unsetenv') and args[0] in keys:
            raise RuntimeError('GPU selection belongs to the controller. Remove the scene device override.')

    sys.addaudithook(check)


if __name__ == '__main__':
    import ctypes
    import pychrono as chrono
    import pychrono.sensor as sensor

    driver = ctypes.CDLL('libcuda.so.1')
    count = ctypes.c_int()
    result = driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count))
    if result or count.value != 1:
        sys.exit(f'CUDA result {result}, visible devices {count.value}')
    system = chrono.ChSystemNSC()
    manager = sensor.ChSensorManager(system)
