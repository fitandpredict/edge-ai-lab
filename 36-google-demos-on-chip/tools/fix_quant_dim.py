"""Make Google's 2019 person_detection model loadable by desktop LiteRT (for the Mac preview only).

The microcontroller model sets quantized_dimension=3 on 1-D tensors that carry a single scale (14 of them).
TFLite Micro ignores it; desktop LiteRT refuses to load the file. Setting it to 0 changes no number in the model.
Writes models/person_detect_google_2019_desktop.tflite; Chip always runs the untouched original.
"""
from pathlib import Path

import flatbuffers
from ai_edge_litert import schema_py_generated as s

ROOT = Path(__file__).resolve().parent.parent
buf = (ROOT / "models" / "person_detect_google_2019.tflite").read_bytes()
m = s.ModelT.InitFromObj(s.Model.GetRootAsModel(buf, 0))
fixed = 0
for sg in m.subgraphs:
    for t in sg.tensors:
        q = t.quantization
        if q is not None and q.quantizedDimension and len(t.shape) <= q.quantizedDimension:
            q.quantizedDimension = 0
            fixed += 1
b = flatbuffers.Builder(1024)
b.Finish(m.Pack(b), file_identifier=b"TFL3")
(ROOT / "models" / "person_detect_google_2019_desktop.tflite").write_bytes(b.Output())
print("fixed", fixed, "tensors")
