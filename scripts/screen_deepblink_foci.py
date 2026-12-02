"""Measure the released deepBlink smFISH graph on one prespecified annotated training field."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
from time import perf_counter
import traceback

import numpy as np

from radiation_edge_ai.audit_utils import sha256_file

WEIGHT = "5098573c46d8948b55dfb9fae96c300de7089326362fd56028928bdcb6aa2713"
PLANE = "3fd26f7ec6948362933087f98998b53be7f13f848a29fd309f2b650bc4b3df01"
POINTS = "dab652b9dfe70f5e72999a1af6205156d10fbdb0d5a70b13fdbb2c1b03f14793"
AUTHOR_DATA = "fae751ccc0dfcb864a5ca83b558847ea6d6c5c6c5d5a1a8e9385381eedbc67b3"


def matched(reference, predicted, radius=5):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    if not len(reference) or not len(predicted):
        return 0
    dist = cdist(reference, predicted)
    penalty = (radius + 1) * (len(reference) + len(predicted) + 1)
    a,b = linear_sum_assignment(np.where(dist <= radius, dist, penalty))
    return int(np.count_nonzero(dist[a,b] <= radius))


def screen(args, receipt):
    import h5py
    from PIL import Image, ImageDraw
    import tensorflow as tf

    for path, digest in ((args.weights, WEIGHT),(args.volume, PLANE),(args.points, POINTS)):
        if sha256_file(path) != digest:
            raise ValueError(f"Unexpected {path.name} identity")
    source = args.author_source/"deepblink"/"data.py"
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != AUTHOR_DATA:
        raise ValueError("Author preprocessing source changed")
    spec = importlib.util.spec_from_file_location("deepblink_public_preparation", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with h5py.File(args.weights) as f:
        config = json.loads(f.attrs["model_config"])
        receipt["layer_counts"] = dict(Counter(i["class_name"] for i in config["config"]["layers"]))
    supported = {"Activation", "Conv2D", "Dropout", "Dense", "GlobalAveragePooling2D", "Multiply",
                 "SpatialDropout2D", "MaxPooling2D", "Concatenate", "UpSampling2D", "InputLayer"}
    if set(receipt["layer_counts"]) - supported:
        raise ValueError("Unexpected released layer type")
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(2)
    start = perf_counter()
    model = tf.keras.models.load_model(args.weights, compile=False)
    receipt.update(load_s=perf_counter()-start, tensorflow=tf.__version__, parameters=model.count_params(), backend="CPU")
    with np.load(args.points, allow_pickle=False) as archive:
        points = archive["reference_zyx"].copy()
    totals = np.zeros(3, dtype=int)
    records = []
    from tifffile import TiffFile

    with TiffFile(args.volume) as stack:
        series = stack.series[0]
        if series.axes != "YXS" or series.shape != (1010, 1362, 50):
            raise ValueError("Expected the released NHDF TIFF with depth interleaved as samples")
        volume = series.asarray()
        receipt["volume_axes"] = series.axes
        receipt["volume_shape"] = list(volume.shape)
        height, width, sections = volume.shape
        x, y = (width-256)//2, (height-256)//2
        depths = [sections//4, sections//2, 3*sections//4]
        for z in depths:
            start = perf_counter()
            image = volume[y:y+256, x:x+256, z].astype(np.float32)
            native_input = module.normalize_image(image)[None,...,None]
            t = perf_counter()
            matrix = model(native_input, training=False).numpy()[0]
            infer_s = perf_counter()-t
            pred = module.get_coordinate_list(matrix, image_size=256, probability=.5)
            ref = points[(points[:,0] == z) & (points[:,1] >= y) & (points[:,1] < y+256)
                         & (points[:,2] >= x) & (points[:,2] < x+256),1:] - np.array([y,x])
            tp = matched(ref,pred)
            totals += (len(ref),len(pred),tp)
            np.savez(args.out/f"z{z:03d}.npz", input=native_input, native=matrix, reference_yx=ref, predicted_yx=pred)
            lo,hi = np.percentile(image, [1,99.5])
            grey = (255*np.clip((image-lo)/max(hi-lo,1.),0,1)).astype(np.uint8)
            overlay = Image.fromarray(grey).convert("RGB")
            draw = ImageDraw.Draw(overlay)
            for color,coords in (("cyan",ref),("orange",pred)):
                for cy,cx in coords:
                    draw.ellipse((cx-3,cy-3,cx+3,cy+3),outline=color)
            overlay.save(args.out/f"z{z:03d}.png")
            records.append(dict(section=z, reference=len(ref), detected=len(pred), matched=tp,
                                neural_s=infer_s, field_s=perf_counter()-start))
    n, k, m = map(int, totals)
    receipt.update(status="native_measured", reference=n, predicted=k, matched=m, crop_yx=[y,x],
                   f1=2*m/(n+k) if n+k else None, sections=records)

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("author_source","weights","volume","points","out"):
        p.add_argument(arg,type=Path)
    args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    result=dict(weights_sha256=WEIGHT, volume_sha256=PLANE, point_archive_sha256=POINTS,
                scope="Three native planes, central 256px of one NHDF training field at 0.5 Gy, 30 min. No dose trend.",
                software_sha256=sha256_file(Path(__file__)))
    try:
        screen(args,result)
    except Exception as exc:
        result.update(status="failed",error=str(exc),traceback=traceback.format_exc())
        raise
    finally:
        (args.out/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")

