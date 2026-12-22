import numpy as np

rng = np.random.default_rng(42)
rows, cols = 12, 24
y_grid, x_grid = np.meshgrid(np.linspace(0, 1, rows), np.linspace(0, 1, cols), indexing="ij")

raw_depth = 8.0 + 4.0 * y_grid + 2.5 * np.abs(x_grid - 0.5) + rng.normal(0, 0.25, (rows, cols))

raw_depth[5:11, 2:8] = 2.2

print(f"Depth map shape: {raw_depth.shape} | raw range: [{raw_depth.min():.2f}, {raw_depth.max():.2f}]")


print("\nPART 1: Normalising")

def normalise_depth(depth_map: np.ndarray) -> np.ndarray:
    d_min = float(np.min(depth_map))
    d_max = float(np.max(depth_map))
    if np.isclose(d_max, d_min):
        return np.zeros_like(depth_map, dtype=float)
    return (d_max - depth_map) / (d_max - d_min)

norm_depth = normalise_depth(raw_depth)
print(f"  Normalised range: [{norm_depth.min():.3f} (far), {norm_depth.max():.3f} (near)]")


print("\nPART 2: Reading a depth map")

CLOSE_THRESHOLD = 0.65
close_mask = norm_depth >= CLOSE_THRESHOLD
close_rows, close_cols = np.where(close_mask)

mid_col = cols / 2.0
left_count = int(np.sum(close_cols < mid_col))
right_count = int(np.sum(close_cols >= mid_col))

if close_mask.sum() == 0:
    obstacle_side = "none"
elif left_count > right_count * 1.2:
    obstacle_side = "LEFT"
elif right_count > left_count * 1.2:
    obstacle_side = "RIGHT"
else:
    obstacle_side = "CENTER / BOTH"

print(f"  Close pixels (norm >= {CLOSE_THRESHOLD}): {int(close_mask.sum())}")
print(f"  Left vs Right close pixels: {left_count} vs {right_count}")
print(f"  Obstacle side: {obstacle_side}")


print("\nPART 3: Parallax")

MAX_SHIFT_PX = 6.0  
def wobble_frame(depth_norm: np.ndarray, max_shift: float = MAX_SHIFT_PX) -> np.ndarray:
    shifted = np.zeros_like(depth_norm)
    h, w = depth_norm.shape
    for r in range(h):
        for c in range(w):
            shift = int(round(depth_norm[r, c] * max_shift))
            new_c = np.clip(c + shift, 0, w - 1)
            shifted[r, new_c] = max(shifted[r, new_c], depth_norm[r, c])
    return shifted

wobble_1 = wobble_frame(norm_depth, MAX_SHIFT_PX)
mean_col_before = float(np.average(np.arange(cols), weights=norm_depth.sum(axis=0) + 1e-6))
mean_col_after = float(np.average(np.arange(cols), weights=wobble_1.sum(axis=0) + 1e-6))
print(f"  Weighted horizontal center shifted from col {mean_col_before:.2f} -> {mean_col_after:.2f}")


print("\nPART 4: Relative, not metres")

scaled_depth = raw_depth * 3.0
norm_scaled = normalise_depth(scaled_depth)

max_abs_diff = float(np.max(np.abs(norm_depth - norm_scaled)))
mean_abs_diff = float(np.mean(np.abs(norm_depth - norm_scaled)))

print(f"  Scaled raw range: [{scaled_depth.min():.2f}, {scaled_depth.max():.2f}]")
print(f"  Max abs diff after normalising:  {max_abs_diff:.6e}")
print(f"  Mean abs diff after normalising: {mean_abs_diff:.6e}")
print("  Conclusion: Normalised maps match (scale/units are relative, not metres).")