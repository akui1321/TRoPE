"""Motion324 integration.

The host encoding flow and surface tracking follow Inception3D/Motion324.
"""

import importlib
import json
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset
import trimesh

from loss import TRoPELoss
from topology import prepare_topology
from trope import CrossAttentionBlock, SelfAttention, TRoPE


MOTION324_COMMIT = '6dc121d81c58ebd06aae8c071c553b742b04c28e'


def configure_motion324(root):
    root = Path(root).expanduser().resolve()
    if not (root / 'model/Pcd_motion.py').is_file():
        raise FileNotFoundError(f'Motion324 source not found at {root}')
    # Keep this repository's src/ first; only upstream model/dataset/utils are imported.
    if str(root) not in sys.path:
        sys.path.insert(1, str(root))
    os.environ['MOTION324_ROOT'] = str(root)
    return root


def load_config(path, motion324_root):
    root = configure_motion324(motion324_root)
    config = OmegaConf.merge(OmegaConf.load(root / 'configs/dyscene.yaml'), OmegaConf.load(path))
    return config


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Motion324TRoPE(nn.Module):
    def __init__(self, config, motion324_root=None):
        super().__init__()
        motion324_root = motion324_root or os.environ.get('MOTION324_ROOT')
        if not motion324_root:
            raise ValueError('Set MOTION324_ROOT to the installed Motion324 source directory.')
        configure_motion324(motion324_root)
        host = importlib.import_module('model.Pcd_motion')
        source = Path(host.__file__).resolve()
        if not source.is_relative_to(Path(motion324_root).expanduser().resolve()):
            raise RuntimeError('A different Motion324 checkout is already imported in this process.')
        self.resize_pos_embed = host.resize_pos_embed
        self.config = config
        self.backbone = host.Motion_Latent_Model(config)
        transformer = config.model.video_encoder.transformer
        method = config.trope
        # Preserve host weights and use PyTorch SDPA on both CUDA and CPU.
        encoder = CrossAttentionBlock(transformer.d, transformer.d_head,
                                        use_qk_norm=transformer.get('use_qk_norm', True))
        encoder.load_state_dict(self.backbone.encoder_cross_attn.state_dict())
        self.backbone.encoder_cross_attn = encoder
        for blocks in (self.backbone.points_transformer_blocks, self.backbone.global_transformer_blocks,
                       self.backbone.local_transformer_blocks):
            for block in blocks:
                attention = SelfAttention(transformer.d, transformer.d_head,
                                            transformer.get('use_qk_norm', True))
                attention.load_state_dict(block.attn.state_dict())
                block.attn = attention
        self.trope = TRoPE(dim=transformer.d, head_dim=transformer.d_head,
                          anchors=method.anchors, plta_heads=method.plta_heads,
                          gamma=method.gamma, taus=method.taus,
                          num_frequencies=method.num_frequencies,
                          frequency_min=method.frequency_min, frequency_max=method.frequency_max,
                          query_chunk=method.query_chunk,
                          use_qk_norm=transformer.get('use_qk_norm', True))
        self.trope.apply(host.init_weights)
        nn.init.zeros_(self.trope.plta.out_proj.weight)
        nn.init.zeros_(self.trope.plta.out_proj.bias)
        nn.init.zeros_(self.trope.plta.ffn[-1].weight)
        nn.init.zeros_(self.trope.plta.ffn[-1].bias)
        self.trope.readout.load_state_dict(self.backbone.decoder_cross_attn.state_dict())
        del self.backbone.decoder_cross_attn
        self.loss_computer = TRoPELoss(method.rho, method.tail_weight, method.tail_warmup)
        self.backbone.image_encoder.requires_grad_(False)
        self.backbone.image_encoder.eval()

    def train(self, mode=True):
        super().train(mode)
        self.backbone.image_encoder.eval()
        return self

    def reference_features(self, points, normals, colors):
        features = torch.cat([self.backbone.point_embed(points), normals, colors], dim=-1)
        return self.backbone.point_normal_rgb_proj(features)

    def encode_motion(self, sample):
        """Reuse the host geometry/video encoders and alternating transformer layers."""
        host = self.backbone
        checkpointing = self.training and self.config.training.use_checkpoint
        every = self.config.training.grad_checkpoint_every
        shape = self.reference_features(sample['ref_shape_pcd'], sample['ref_shape_normals'],
                                        sample['ref_shape_rgbs'])
        batch = shape.shape[0]
        tokens = host.learnable_tokens.expand(batch, -1, -1)
        geometry = host.encoder_cross_attn(tokens, shape, shape)
        geometry = host.pass_pcd_layers(geometry, checkpointing, every)

        video = sample['rgb_video']  # [B, T, H, W, 3], RGB in [0, 1]
        frames = video.shape[1]
        images = video.permute(0, 1, 4, 2, 3).flatten(0, 1)
        images = F.interpolate(images, (host.image_size, host.image_size), mode='bilinear',
                               align_corners=False)
        with torch.no_grad(), torch.autocast(device_type=images.device.type, enabled=False):
            image_tokens = host.image_encoder(images.float())
        video_tokens = image_tokens.reshape(batch, frames * image_tokens.shape[1], -1)
        positions = host.pos_embed
        if frames != host.latent_length:
            positions = self.resize_pos_embed(positions,
                (host.latent_length, host.latent_size, host.latent_size),
                (frames, host.latent_size, host.latent_size))
        video_tokens = host.pos_drop(video_tokens + positions)
        video_tokens = video_tokens.reshape(batch, frames, image_tokens.shape[1], -1)
        special = torch.cat([host.special_token_0[:, None],
                             host.special_token_rest[:, None].expand(-1, frames - 1, -1, -1)], dim=1)
        input_tokens = torch.cat([special.expand(batch, -1, -1, -1),
                                  geometry[:, None].expand(-1, frames, -1, -1), video_tokens], dim=2)
        input_tokens = host.transformer_input_layernorm(input_tokens)
        output = host.pass_alternating_attention(input_tokens, checkpointing, every)
        return output[:, :, 4:4 + host.num_learnable_tokens]

    def forward(self, sample):
        motion = self.encode_motion(sample)
        features = self.reference_features(sample['ref_pcd'], sample['ref_normal'], sample['ref_rgb'])
        prediction = self.trope(features, motion, sample['ref_pcd'], sample,
                                 coordinate_head=self.backbone.shared_mlp_output)
        result = dict(pcd_moved=prediction)
        if 'point_clouds' in sample:
            result['loss_metrics'] = self.loss_computer(prediction, sample['point_clouds'],
                                                       sample.get('step', 0))
        return result


def load_weights(model, path, initialize=False):
    """Load release weights."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    state = checkpoint.get('model', checkpoint.get('state_dict', checkpoint))
    expected = model.state_dict()
    mapped, unexpected = {}, []
    for name, value in state.items():
        name = name.removeprefix('module.')
        if name.startswith('local_plta.'):
            name = name.replace('local_plta.', 'trope.plta.', 1)
        elif name.startswith('sync_decoder_cross_attn.'):
            name = name.replace('sync_decoder_cross_attn.', 'trope.retrieval.', 1)
        elif name.startswith('decoder_cross_attn.'):
            name = name.replace('decoder_cross_attn.', 'trope.readout.', 1)
        elif not name.startswith(('backbone.', 'trope.')):
            name = 'backbone.' + name
        if name in expected:
            mapped[name] = value
        else:
            unexpected.append(name)
    status = model.load_state_dict(mapped, strict=False)
    allowed = ('trope.plta.', 'trope.retrieval.') if initialize else ()
    missing = [key for key in status.missing_keys if not key.startswith(allowed)]
    if missing or unexpected:
        raise RuntimeError(f'Checkpoint does not match TRoPE. Missing: {missing}; '
                           f'unexpected: {unexpected}')
    print(f'Loaded {path}' + (' for fine-tuning initialization' if initialize else ''))
    return checkpoint


def collate_samples(samples):
    return {key: torch.stack([sample[key] for sample in samples])
            if torch.is_tensor(samples[0][key]) else [sample[key] for sample in samples]
            for key in samples[0]}


def load_uv_texture(path):
    """Read face UVs."""
    with np.load(path, allow_pickle=False) as data:
        uv = np.asarray(data['face_uvs'], dtype=np.float64).copy()
        texture = np.asarray(data['texture_array'])
        corrected = 'uv_tile_order' in data and data['uv_tile_order'].item() == 'top_to_bottom_v2'
    height, width = texture.shape[:2]
    tiles = int(round(height / max(width, 1)))
    if not corrected and tiles > 1 and abs(height / max(width, 1) - tiles) < 1e-6:
        v = np.clip(uv[..., 1], 0, 1 - np.finfo(np.float64).eps) * tiles
        tile = np.floor(v)
        uv[..., 1] = np.clip((v - tile + tiles - 1 - tile) / tiles, 0, 1)
    return uv, texture


class Motion324Dataset(Dataset):
    def __init__(self, root, split, config, training=True):
        self.root, self.config, self.training = Path(root), config, training
        self.names = [line.strip() for line in Path(split).read_text().splitlines()
                      if line.strip() and not line.lstrip().startswith('#')]
        if not self.names:
            raise ValueError('The split list is empty.')

    def __len__(self):
        return len(self.names)

    @staticmethod
    def frame_number(path):
        return int(re.search(r'frame_(\d+)', path.name).group(1))

    def __getitem__(self, index):
        if self.training:
            return self.load_sample(index)
        numpy_state, python_state = np.random.get_state(), random.getstate()
        try:
            np.random.seed(index)
            random.seed(index)
            return self.load_sample(index)
        finally:
            np.random.set_state(numpy_state)
            random.setstate(python_state)

    def load_sample(self, index):
        from dataset.dataset_utils import track_with_normal_rgb
        name = self.names[index]
        pcd_dir = self.root / 'pcds' / f'{name}_pointclouds'
        image_dir = self.root / 'images' / f'{name}_images'
        cameras = sorted(p for p in image_dir.glob('camera_*') if p.is_dir())
        if not cameras:
            raise FileNotFoundError(f'No camera directories in {image_dir}')
        camera = random.choice(cameras) if self.training else cameras[0]
        pcds = {self.frame_number(p): p for p in pcd_dir.glob('frame_*.npy')}
        images = {self.frame_number(p): p for p in camera.glob('frame_*.*')
                  if p.suffix.lower() in ('.png', '.jpg', '.jpeg')}
        count, stride = self.config.training.frames, self.config.training.stride
        starts = [i for i in sorted(pcds) if all(i + j * stride in pcds and
                  i + j * stride in images for j in range(count))]
        if not starts:
            raise ValueError(f'{name}: fewer than {count} matching frames at stride {stride}.')
        start = random.choice(starts) if self.training else starts[0]
        ids = [start + j * stride for j in range(count)]
        if self.training and random.random() < self.config.training.get('time_reverse_prob', 0.0):
            ids.reverse()
        vertices = np.stack([np.load(pcds[i]) for i in ids]).astype(np.float32)
        video = np.stack([np.asarray(Image.open(images[i]).convert('RGB')) for i in ids]) / 255.0
        faces = np.load(pcd_dir / 'faces.npy').astype(np.int64)
        face_uvs, texture = load_uv_texture(pcd_dir / 'uv_face_texture.npz')
        mesh = trimesh.Trimesh(vertices=vertices[0], faces=faces, process=False)
        shape, normals, colors, _ = track_with_normal_rgb(
            mesh, vertices[:1], faces, self.config.training.num_shape_samples, face_uvs, texture)
        points, point_normals, point_colors, face_ids = track_with_normal_rgb(
            mesh, vertices, faces, self.config.training.num_pcd_samples, face_uvs, texture)
        sample = dict(obj_name=name, rgb_video=torch.tensor(video, dtype=torch.float32),
                      ref_shape_pcd=shape[0], ref_shape_normals=normals[0], ref_shape_rgbs=colors[0],
                      ref_pcd=points[0], ref_normal=point_normals[0], ref_rgb=point_colors[0],
                      point_clouds=points)
        sample.update(prepare_topology(vertices[0], faces, points[0].numpy(), face_ids,
                                       **OmegaConf.to_container(self.config.trope)))
        return sample


def prepare_mesh(path, config, device):
    from scipy.spatial import cKDTree
    mesh = trimesh.load(path, force='mesh', process=False)
    vertex_indices = np.asarray(mesh.metadata.get('vertex_indices', np.arange(len(mesh.vertices))),
                                dtype=np.int64)
    vertices = np.zeros((vertex_indices.max() + 1, 3), dtype=np.float32)
    vertices[vertex_indices] = np.asarray(mesh.vertices, dtype=np.float32)
    faces = vertex_indices[mesh.faces]
    center = np.zeros(3, dtype=np.float32)
    scale = np.float32(1)
    if not mesh.metadata.get('model_coordinates', False):
        center = (vertices.max(0) + vertices.min(0)) / 2
        scale = 2 * np.abs(vertices - center).max()
    if not np.isfinite(vertices).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Reference mesh has invalid or degenerate coordinates.')
    vertices = (vertices - center) / scale
    reference = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    mesh.vertices = vertices[vertex_indices]
    mesh.metadata['vertex_indices'] = vertex_indices.tolist()
    points, face_ids = trimesh.sample.sample_surface(reference, config.training.num_shape_samples)
    barycentric = trimesh.triangles.points_to_barycentric(reference.triangles[face_ids], points)
    normals = np.einsum('ij,ijk->ik', barycentric, reference.vertex_normals[faces[face_ids]])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    if mesh.visual.kind == 'texture':
        material = mesh.visual.material
        image = getattr(material, 'baseColorTexture', None)
        image = image if image is not None else getattr(material, 'image', None)
        if image is None or mesh.visual.uv is None:
            raise ValueError('Textured mesh is missing its UV coordinates or texture image.')
        texture = np.asarray(image.convert('RGB'))
        uv = np.einsum('ij,ijk->ik', barycentric, mesh.visual.uv[mesh.faces[face_ids]])
        x = np.clip((uv[:, 0] * (texture.shape[1] - 1)).astype(int), 0, texture.shape[1] - 1)
        y = np.clip(((1 - uv[:, 1]) * (texture.shape[0] - 1)).astype(int), 0, texture.shape[0] - 1)
        sample_colors = texture[y, x] / 255.0
    else:
        colors = mesh.visual.vertex_colors[mesh.faces[face_ids], :3] / 255.0
        sample_colors = np.einsum('ij,ijk->ik', barycentric, colors)
    _, nearest = cKDTree(points).query(vertices, k=1)
    colors = sample_colors[nearest]
    sample = dict(ref_pcd=vertices,
                  ref_normal=np.asarray(reference.vertex_normals, dtype=np.float32),
                  ref_rgb=colors.astype(np.float32),
                  ref_shape_pcd=points.astype(np.float32),
                  ref_shape_normals=normals.astype(np.float32),
                  ref_shape_rgbs=sample_colors.astype(np.float32))
    sample = {key: torch.from_numpy(value) for key, value in sample.items()}
    sample.update(prepare_topology(vertices, faces,
                                   **OmegaConf.to_container(config.trope)))
    sample = {key: value[None].to(device) for key, value in sample.items()}
    return sample, mesh, center, scale


def seam_consistency(reference, faces, prediction):
    """A.2.5: average displacements at exactly matched reference boundary edges."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    edges, counts = np.unique(edges, axis=0, return_counts=True)
    _, canonical = np.unique(reference, axis=0, return_inverse=True)
    groups = defaultdict(list)
    for edge in edges[counts == 1]:
        keys = canonical[edge]
        if keys[0] != keys[1]:
            aligned = edge if keys[0] < keys[1] else edge[::-1]
            groups[tuple(sorted(keys))].append(aligned)
    parent = np.arange(len(reference))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for group in groups.values():
        if len(group) == 2:
            for a, b in zip(*group):
                a, b = find(a), find(b)
                parent[max(a, b)] = min(a, b)
    members = defaultdict(list)
    for i in range(len(reference)):
        members[find(i)].append(i)
    output = prediction.copy()
    for ids in members.values():
        if len(ids) > 1:
            delta = prediction[:, ids].astype(np.float64) - reference[ids].astype(np.float64)
            output[:, ids] = reference[ids] + delta.mean(axis=1, keepdims=True)
    return output


@torch.no_grad()
def run_inference(args):
    seed_everything(args.seed)
    if torch.device(args.device).type == 'cpu':
        os.environ.setdefault('XFORMERS_DISABLED', '1')
    config = load_config(args.config, args.motion324_root)
    device = torch.device(args.device)
    model = Motion324TRoPE(config, args.motion324_root).to(device)
    load_weights(model, args.checkpoint)
    model.eval()
    sample, mesh, center, scale = prepare_mesh(args.mesh, config, device)
    frames = args.frames if args.frames is not None else config.training.frames
    if frames < 1 or args.stride < 1 or args.start_frame < 0:
        raise ValueError('Frames/stride must be positive and start-frame nonnegative.')
    selected = list(range(args.start_frame, args.start_frame + frames * args.stride, args.stride))
    if Path(args.video).is_dir():
        paths = sorted((p for p in Path(args.video).iterdir()
                        if p.suffix.lower() in ('.png', '.jpg', '.jpeg')),
                       key=lambda p: [int(x) if x.isdigit() else x for x in re.split(r'(\d+)', p.name)])
        video = [np.asarray(Image.open(paths[i]).convert('RGB')) for i in selected if i < len(paths)]
    else:
        reader = imageio.get_reader(args.video)
        try:
            video = [reader.get_data(i)[..., :3] for i in selected]
        finally:
            reader.close()
    if len(video) != frames:
        raise ValueError(f'Expected {frames} input frames, found {len(video)}.')
    if not args.no_segmentation:
        from utils.inference_utils import load_u2net_model, segment_foreground_with_u2net
        segmenter = load_u2net_model(device=str(device))
        if segmenter is None:
            raise RuntimeError('Foreground segmentation could not be loaded. Prepare the video '
                               'foreground separately and use --no-segmentation.')
        video, _ = segment_foreground_with_u2net(np.stack(video), segmenter, str(device))
    sample['rgb_video'] = torch.tensor(np.stack(video), device=device, dtype=torch.float32)[None] / 255
    amp = device.type == 'cuda' and config.training.use_amp
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
        prediction = model(sample)['pcd_moved'][0].float().cpu().numpy()
    raw = prediction.copy()
    vertex_indices = np.asarray(mesh.metadata['vertex_indices'], dtype=np.int64)
    reference = sample['ref_pcd'][0].cpu().numpy()
    faces = vertex_indices[mesh.faces]
    if args.seam_consistency:
        prediction = seam_consistency(reference, faces, prediction)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'prediction.npz', prediction=prediction, raw_prediction=raw,
                        reference=reference, faces=faces,
                        frame_indices=selected, center=center, scale=scale)
    mesh_dir = output / 'meshes'
    mesh_dir.mkdir(exist_ok=True)
    result = mesh.copy()
    for i, vertices in enumerate(prediction):
        result.vertices = vertices[vertex_indices] * scale + center
        result.export(mesh_dir / f'frame_{i:04d}.obj', write_texture=(i == 0))
    (output / 'metadata.json').write_text(json.dumps(dict(checkpoint=str(args.checkpoint),
        frames=selected, seam_consistency=args.seam_consistency,
        npz_coordinates='host normalized', obj_coordinates='input mesh',
        motion324_commit=MOTION324_COMMIT), indent=2))
    print(f'Saved trajectories and {len(prediction)} meshes to {output}')
