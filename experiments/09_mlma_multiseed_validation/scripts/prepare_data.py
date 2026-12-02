from mlma_common import SPLITS, load_frames

frames = load_frames()
print("Frozen splits restored:", SPLITS)
for task, parts in frames.items():
    print(task, {name: len(frame) for name, frame in parts.items()})
