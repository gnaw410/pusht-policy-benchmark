"""Compatibility adapter for LeRobot's legacy PushT checkpoint (no network changes)."""
import json
from pathlib import Path
import numpy as np
import torch
import draccus
from safetensors.torch import load_file
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy


class PushTPolicy:
    def __init__(self, model_dir: Path, device: str = "cuda", denoise_steps: int = 100):
        data = json.loads((model_dir / "config.json").read_text())
        data.pop("type", None)
        data["device"] = device
        data["num_inference_steps"] = denoise_steps
        config = draccus.decode(DiffusionConfig, data)
        self.device = device
        self.policy = DiffusionPolicy(config)
        weights = load_file(str(model_dir / "model.safetensors"))
        # Legacy checkpoint bundled normalization; newer LeRobot uses separate processors.
        network = {k: v for k, v in weights.items() if k.startswith("diffusion.")}
        self.policy.load_state_dict(network, strict=True)
        self.policy.to(device).eval()
        self.norm = {k: v.to(device) for k, v in weights.items() if not k.startswith("diffusion.")}
        self.parameter_count = sum(p.numel() for p in self.policy.parameters())

    def reset(self) -> None:
        self.policy.reset()

    def needs_prediction(self) -> bool:
        return not self.policy._queues["action"]

    @torch.inference_mode()
    def act(self, observation: dict) -> np.ndarray:
        image = torch.as_tensor(observation["pixels"], device=self.device).permute(2, 0, 1).float() / 255
        state = torch.as_tensor(observation["agent_pos"], dtype=torch.float32, device=self.device)
        mean = self.norm["normalize_inputs.buffer_observation_image.mean"]
        std = self.norm["normalize_inputs.buffer_observation_image.std"]
        low = self.norm["normalize_inputs.buffer_observation_state.min"]
        high = self.norm["normalize_inputs.buffer_observation_state.max"]
        action = self.policy.select_action({
            "observation.image": ((image - mean) / (std + 1e-8)).unsqueeze(0),
            "observation.state": (2 * (state - low) / (high - low + 1e-8) - 1).unsqueeze(0),
        })
        low = self.norm["unnormalize_outputs.buffer_action.min"]
        high = self.norm["unnormalize_outputs.buffer_action.max"]
        return ((action[0] + 1) / 2 * (high - low) + low).cpu().numpy()
