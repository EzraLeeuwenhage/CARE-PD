"""Renders SMPL meshes with Blender (headless), as a single frame, a full sequence or a trail of all frames.

Run it from a normal Python 3.9 environment. The script computes the mesh vertices with the SMPL model and then
starts Blender as a subprocess, which runs the same script inside Blender's own Python to render the images.

Usage (from the repository root):
  python -m thesis.src.utils.rendering.render_smpl_with_blender --pkl_path PKL --sequence_key gt_000
      --frame_idx 15 --output_path thesis/visualizations/gt_000_frame15.png
  python -m thesis.src.utils.rendering.render_smpl_with_blender --pkl_path PKL --sequence_key gt_000

Blender must be installed; `--blender` gives its executable (default: `blender`). The rest of the repository
does not need it.
"""

import argparse
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

# If bpy imports successfully, we are running inside Blender's embedded Python.
# If it fails, we are in the normal Python 3.9 environment.
try:
    import bpy

    INSIDE_BLENDER = True
except ImportError:
    INSIDE_BLENDER = False


def parse_arguments(inside_blender=False):
    """Parses arguments depending on execution context."""
    if inside_blender:
        # Blender passes its own arguments; slice only the ones after '--'
        argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    else:
        argv = sys.argv[1:]

    parser = argparse.ArgumentParser(description="Headless Blender SMPL Renderer")

    # Dataset and Sequence Selectors (Python phase)
    parser.add_argument(
        "--pkl_path",
        type=str,
        default="thesis/data/processed/JointModel-MLP-Baseline/SMPL/ground_truth.pkl",
        help="Path to the SMPL dataset .pkl file",
    )
    parser.add_argument(
        "--sequence_key",
        type=str,
        default="gt_000",
        help="Name or index of sequence to render (e.g., 'gt_000', 'gen_001', 'seq_000')",
    )
    parser.add_argument(
        "--frame_idx", type=int, default=None, help="Specific frame to render. If None, renders the entire sequence."
    )

    # Model and Mesh Assets
    parser.add_argument(
        "--smpl_model_path",
        type=str,
        default="thesis/data/care_pd_preprocessing/SMPL_NEUTRAL.pkl",
        help="Path to neutral SMPL body model",
    )
    parser.add_argument(
        "--faces_path",
        type=str,
        default="thesis/data/care_pd_preprocessing/smpl_faces.npy",
        help="Path to SMPL topological faces .npy file",
    )

    # Render Settings
    parser.add_argument(
        "--model_name",
        type=str,
        default="JointModel-MLP-Baseline",
        help="Model directory name under thesis/visualizations",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Direct file output path (overrides model_name / rendered_smpl folder if set)",
    )
    parser.add_argument("--resolution", type=int, default=500, help="Square resolution of the output image")
    parser.add_argument(
        "--render_engine",
        type=str,
        default="CYCLES",
        choices=["CYCLES", "BLENDER_EEVEE"],
        help="Blender render engine to use",
    )

    # Trail mode: all frames of --vertices_npy as copies in one scene, one still (side view, orthographic camera)
    parser.add_argument(
        "--vertices_npy",
        type=str,
        default=None,
        help="Precomputed (T, 6890, 3) vertices (SMPL coordinates, y up); skips the pkl and SMPL",
    )
    parser.add_argument("--trail", action="store_true", help="Render all frames together in one still")
    parser.add_argument("--color", type=str, default="#d9991f", help="Trail colour (hex); earlier frames lighter")
    parser.add_argument("--ortho_scale", type=float, default=7.0, help="Trail: metres covered horizontally")
    parser.add_argument("--center_x", type=float, default=3.1, help="Trail: horizontal centre of the view (m)")
    parser.add_argument("--aspect", type=float, default=3.4, help="Trail: image width / height")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples")
    parser.add_argument("--gpu", action="store_true", help="Cycles on the GPU (CUDA/OptiX), e.g. on Colab")

    # Internal Bridge (Blender phase)
    parser.add_argument("--blender", type=str, default="blender", help="Blender executable")
    parser.add_argument(
        "--temp_vertices_path",
        type=str,
        default="temp_blender_vertices.npy",
        help="Internal bridge path for computed 3D vertices",
    )

    return parser.parse_args(argv)


def find_sequence_in_pkl(pkl_data, sequence_key):
    """Finds a sequence by key in the nested {patient: {walk: data}} dict.

    Returns:
        Tuple (sequence data, resolved key "<patient>__<walk>").
    """
    if "__" in sequence_key:
        subj, walk = sequence_key.split("__", 1)
        if subj in pkl_data and walk in pkl_data[subj]:
            return pkl_data[subj][walk], sequence_key

    for subj, walks in pkl_data.items():
        if isinstance(walks, dict):
            if sequence_key in walks:
                return walks[sequence_key], f"{subj}__{sequence_key}"

            idx_str = sequence_key.split("_")[-1]
            for walk_k in walks.keys():
                if walk_k.endswith(f"_{idx_str}") or walk_k == sequence_key:
                    return walks[walk_k], f"{subj}__{walk_k}"

    raise KeyError(f"No valid sequences found in PKL data for sequence_key: '{sequence_key}'")


def compute_mesh_vertices(seq_data, smpl_model_path, faces_path, frame_idx=None):
    """Runs the SMPL model on a sequence and returns the mesh vertices."""
    import torch
    from smplx.body_models import SMPL

    pose = seq_data["pose"]
    trans = seq_data["trans"]
    betas = seq_data.get("beta", np.zeros((1, 10), dtype=np.float32))
    T = pose.shape[0]

    pose_t = torch.tensor(pose, dtype=torch.float32)
    trans_t = torch.tensor(trans, dtype=torch.float32)
    betas_t = torch.tensor(np.tile(betas, (T, 1)) if betas.shape[0] != T else betas, dtype=torch.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    smpl = SMPL(model_path=smpl_model_path, num_betas=10).to(device)

    faces_file = Path(faces_path)
    if not faces_file.exists():
        faces_file.parent.mkdir(parents=True, exist_ok=True)
        np.save(faces_file, smpl.faces)

    with torch.no_grad():
        out = smpl(
            betas=betas_t.to(device), body_pose=pose_t[:, 3:72].to(device), global_orient=pose_t[:, :3].to(device)
        )
        vertices = (out.vertices + trans_t.to(device)[:, None, :]).cpu().numpy()

    # If sequence requested, return all frames. If single frame, slice it but keep the (1, V, 3) dimension
    if frame_idx is not None:
        idx = max(0, min(frame_idx, T - 1))
        return vertices[[idx]], T, "Single"
    else:
        return vertices, T, "Sequence"


def trigger_blender_subprocess(args):
    """Computes the mesh vertices, stores them in a temporary file and runs Blender on them."""
    import joblib

    if args.vertices_npy is not None:
        vertices_array, resolved_key, mode = np.load(args.vertices_npy), args.sequence_key, "Precomputed"
    else:
        print(f"\n--- [Pipeline] Loading SMPL dataset: {args.pkl_path} ---")
        pkl_file = Path(args.pkl_path).resolve()
        pkl_data = joblib.load(pkl_file)
        seq_data, resolved_key = find_sequence_in_pkl(pkl_data, args.sequence_key)

        # Compute 3D mesh vertices
        vertices_array, total_frames, mode = compute_mesh_vertices(
            seq_data, args.smpl_model_path, args.faces_path, args.frame_idx
        )
    print(f"  -> Extracted {mode}: '{resolved_key}' (Vertices Shape: {vertices_array.shape})")

    temp_vert_path = Path(f"temp_blender_vertices_{Path(args.output_path or resolved_key).stem}.npy").resolve()
    np.save(temp_vert_path, vertices_array)

    # Resolve and ensure output folder exists
    if args.output_path is not None:
        out_file = Path(args.output_path).resolve()
    else:
        out_dir = Path("thesis/visualizations") / args.model_name / "rendered_smpl"
        out_file = (out_dir / f"{resolved_key}.png").resolve()

    out_file.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        args.blender,
        "--background",
        "--python",
        Path(__file__).resolve().as_posix(),
        "--",
        "--temp_vertices_path",
        temp_vert_path.as_posix(),
        "--faces_path",
        Path(args.faces_path).resolve().as_posix(),
        "--output_path",
        out_file.as_posix(),
        "--sequence_key",
        resolved_key,
        "--render_engine",
        args.render_engine,
        "--resolution",
        str(args.resolution),
        "--color",
        args.color,
        "--ortho_scale",
        str(args.ortho_scale),
        "--center_x",
        str(args.center_x),
        "--aspect",
        str(args.aspect),
        "--samples",
        str(args.samples),
    ]
    if args.trail:
        cmd.append("--trail")
    if args.gpu:
        cmd.append("--gpu")
    if args.frame_idx is not None:
        cmd.extend(["--frame_idx", str(args.frame_idx)])

    print("\n[Python 3.9] Triggering Blender Subprocess...")
    try:
        subprocess.run(cmd, check=True)
        print("\n[Python 3.9] Render Process Complete!")
    except subprocess.CalledProcessError as e:
        print(f"\n[Python 3.9] ERROR: Blender process failed with exit code {e.returncode}")
    finally:
        if temp_vert_path.exists():
            temp_vert_path.unlink()


# blender python logic
def setup_blender_scene(resolution, engine):
    """Resets Blender to an empty scene with the given resolution and render engine."""
    bpy.ops.wm.read_factory_settings(use_empty=True)

    bpy.context.scene.render.engine = engine
    bpy.context.scene.render.resolution_x = resolution
    bpy.context.scene.render.resolution_y = resolution
    bpy.context.scene.render.film_transparent = False
    bpy.context.scene.render.image_settings.file_format = "PNG"
    bpy.context.scene.render.image_settings.color_mode = "RGBA"

    # FIXED CAMERA: Pulled back and up to capture the whole head
    bpy.ops.object.camera_add(location=(3.5, -3.5, 3.0))
    camera = bpy.context.object
    camera.rotation_euler = (math.radians(65), 0.0, math.radians(45))
    bpy.context.scene.camera = camera

    # Solid Light-Grey Studio Floor
    bpy.ops.mesh.primitive_plane_add(size=50, location=(0, 0, 0))
    floor = bpy.context.object
    floor_mat = bpy.data.materials.new(name="StudioFloor")
    floor_mat.use_nodes = True
    floor_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1.0)
    floor_mat.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.9
    floor.data.materials.append(floor_mat)

    # Lighting
    bpy.ops.object.light_add(type="SUN", location=(5, 5, 5))
    sun = bpy.context.object
    sun.data.energy = 4.0
    sun.rotation_euler = (math.radians(45), math.radians(10), math.radians(45))

    bpy.ops.object.light_add(type="AREA", location=(-5, -5, 3))
    fill = bpy.context.object
    fill.data.energy = 100.0
    fill.data.size = 5.0

    return camera


def create_mld_golden_material():
    """Creates the golden material that the body mesh is rendered with."""
    mat = bpy.data.materials.new(name="GoldenSMPL")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (0.85, 0.60, 0.15, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.35
    bsdf.inputs["Metallic"].default_value = 0.15
    return mat


def build_smpl_mesh(vertices, faces, name="SMPL_Character"):
    """Creates a smooth-shaded Blender mesh object from vertices and faces."""
    mesh = bpy.data.meshes.new(name + "_Mesh")
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    mesh.from_pydata(vertices.tolist(), [], faces.tolist())
    mesh.update()
    for poly in mesh.polygons:
        poly.use_smooth = True
    return obj


def hex_to_linear(hex_color):
    """Converts a hex colour such as '#c8c7c2' to linear RGB, the colour space of Blender materials."""
    rgb = [int(hex_color.lstrip("#")[i : i + 2], 16) / 255 for i in (0, 2, 4)]
    return [c**2.2 for c in rgb]


def render_trail(args, vertices_array, faces):
    """Renders all frames as copies in one scene: a still image of the whole walk.

    Walking direction is the SMPL x axis, height y (floor at 0), sideways z. The camera is orthographic, from the
    side and slightly above, with a fixed scale, so that rows rendered with the same `ortho_scale` and `center_x`
    share one distance scale.
    """
    scene = bpy.context.scene
    scene.render.resolution_y = int(round(args.resolution / args.aspect))
    if args.render_engine == "CYCLES":
        scene.cycles.samples = args.samples
        if args.gpu:
            prefs = bpy.context.preferences.addons["cycles"].preferences
            for device_type in ("OPTIX", "CUDA"):
                try:
                    prefs.compute_device_type = device_type
                    break
                except TypeError:
                    continue
            prefs.get_devices()
            for d in prefs.devices:
                d.use = True
            scene.cycles.device = "GPU"
    scene.world = bpy.data.worlds.new("White") if scene.world is None else scene.world
    scene.world.color = (1.0, 1.0, 1.0)

    # White page: transparent background, floor only catches the shadows (Cycles)
    scene.render.film_transparent = True
    for obj in bpy.data.objects:
        if obj.type == "MESH" and obj.name.startswith("Plane"):
            obj.is_shadow_catcher = True

    camera = scene.camera
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = args.ortho_scale
    camera.location = (args.center_x, -12.0, 3.0)
    camera.rotation_euler = (math.radians(80), 0.0, 0.0)

    floor_z = -float(np.min(vertices_array[:, :, 1]))
    base = np.array(hex_to_linear(args.color))
    n = len(vertices_array)
    for i, verts in enumerate(vertices_array):
        obj = build_smpl_mesh(verts, faces, name=f"SMPL_{i:02d}")
        mat = bpy.data.materials.new(name=f"Trail_{i:02d}")
        mat.use_nodes = True
        bsdf = mat.node_tree.nodes["Principled BSDF"]
        w = 0.5 * (1 - i / max(n - 1, 1))  # earlier copies mixed towards white
        bsdf.inputs["Base Color"].default_value = (*(base * (1 - w) + w), 1.0)
        bsdf.inputs["Roughness"].default_value = 0.5
        obj.data.materials.append(mat)
        obj.rotation_euler = (math.radians(90), 0, 0)
        obj.location.z = floor_z
    scene.render.filepath = Path(args.output_path).as_posix()
    bpy.ops.render.render(write_still=True)
    print(f"[Blender] Rendered trail of {n} frames -> {scene.render.filepath}")


def main_blender(args):
    """Entry point inside Blender: builds the scene from the vertices file and renders it."""
    print(f"\n[Blender] Processing scene for: {args.sequence_key}")

    vertices_array = np.load(args.temp_vertices_path)  # Shape: (T, 6893, 3)
    faces = np.load(args.faces_path)
    num_frames = vertices_array.shape[0]

    setup_blender_scene(args.resolution, args.render_engine)
    if args.trail:
        return render_trail(args, vertices_array, faces)
    camera = bpy.context.scene.camera

    # Calculate the center of the entire walking trajectory across all T frames
    center_x = np.mean(vertices_array[:, :, 0])
    center_y = np.mean(-vertices_array[:, :, 2])

    # Position the camera relative to this global center point
    camera.location.x = center_x + 4.5
    camera.location.y = center_y - 4.5
    camera.location.z = 3.5

    # Initialize the mesh using the first frame
    character_obj = build_smpl_mesh(vertices_array[0], faces)
    character_obj.data.materials.append(create_mld_golden_material())
    out_path = Path(args.output_path)

    # Loop over the T dimension and render each frame
    for t in range(num_frames):
        character_obj.data.vertices.foreach_set("co", vertices_array[t].flatten())
        character_obj.data.update()

        # Reset transforms, orient Z-up, update View Layer
        character_obj.rotation_euler = (math.radians(90), 0, 0)
        character_obj.location.z = -np.min(vertices_array[t, :, 1])

        if num_frames == 1:
            bpy.context.scene.render.filepath = out_path.as_posix()
        else:
            frame_path = out_path.with_name(f"{out_path.stem}_f{t:03d}{out_path.suffix}")
            bpy.context.scene.render.filepath = frame_path.as_posix()

        bpy.ops.render.render(write_still=True)
        print(f"[Blender] Rendered frame {t + 1}/{num_frames} -> {bpy.context.scene.render.filepath}")


if __name__ == "__main__":
    if not INSIDE_BLENDER:
        trigger_blender_subprocess(parse_arguments(inside_blender=False))
    else:
        main_blender(parse_arguments(inside_blender=True))
