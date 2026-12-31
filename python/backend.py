""" Model backends: same call, same output, different engine underneath

    model = load_model("onnx", "models/yolo26n.onnx)        # Mac
    model = load_model("trt", "models/yolov8n_fp16.engine)  # Jetson Nano
    out = model.infer(x)       #x: (1, 3, 640, 640) float -> out: (1, 4 + classes, 8400)
    

Everything after the model (postprocess, tracker) is identical for both
"""

import numpy as np 

class OnnxBackend(object):
    "ONNX Runtime: what runs on th Mac"
    
    def __init__(self, path):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path)
        self.input_name = self.sess.get_inputs()[0].name
        
    def infer(self, x):
        return self.sess.run(None, {self.input_name: x}) [0]


class TensorRTBackend(object):
    """ TensorRT engine: What runs on the Jetson Nano.
    
    Needs the 'tensorrt' package (come with JetPack) and 'pycuda'
    (pip install pycuda on the Nano). Not testable on the Mac.
    Assumes one input and one output with fixed shapes (static engine).
    """

    def __init__(self, path):
        import tensorrt as trt 
        import pycuda.autoinit               # noqa: F401 creates the CUDA context
        import pycuda.driver as cuda
        self.cuda = cuda
        
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, "rb") as f:
            runtime = trt.Runtime(logger)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        
        if self.engine is None:
            raise RuntimeError("could not load engine (built on a different GPU or " 
                               "TensorRT version?): %s" %  path)
        
        self.context = self.engine.create_execution_context()
        
        self.bindings = []
        for i in range(self.engine.num_bindings):
            shape = tuple(self.engine.get_binding_shape(i))
            if any(d < 0 for d in shape):
                raise RuntimeError ("dynamic shape %s: build the engine with a fixed size" % (shape, ))  
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            host = cuda.pagelocked_empty(int(np.prod(shape)), dtype)    # CPU-side buffer
            dev = cuda.mem_alloc(host.nbytes)       # GPU-side buffer
            self.bindings.append(int(dev))
            if self.engine.binding_is_input(i):
                self.h_in, self.d_in, self.in_shape = host, dev, shape
            else:
                self.h_out, self.d_out, self.out_shape = host, dev, shape

    def infer(self, x):
        if tuple(x.shape) != self.in_shape:
            raise ValueError("input shape %s, engine expects %s" %(x.shape, self.in_shape))
        np.copyto(self.h_in.reshape(self.in_shape), x)      # one copy, not two
        self.cuda.memcpy_htod(self.d_in, self.h_in)     # CPU -> GPU
        self.context.execute_v2(self.bindings)           # run the engine
        if not hasattr(self, "_out_ring"):      # three normal-memory buffers, used in turn
            self._out_ring = [np.empty(self.h_out.size, dtype=self.h_out.dtype) for _ in range(3)]
            self._out_i = 0
        buf = self._out_ring[self._out_i]
        self._out_i = (self._out_i + 1) % 3
        self.cuda.memcpy_dtoh(buf, self.d_out)   # GPU -> CPU (wait for the GPU)       
        return buf.reshape(self.out_shape)      # normal memory: the CPU reads it fast (pinned memory is slow to read on the Jetson)

def load_model(backend, path):
    if backend == "onnx":
        return OnnxBackend(path)
    if backend == "trt":
        return TensorRTBackend(path)
    raise ValueError("backend must be 'onnx' or 'trt', got %r" % backend)