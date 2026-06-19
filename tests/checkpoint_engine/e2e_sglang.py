import os

import pytest
import ray
import torch

# from tests.checkpoint_engine.test_utils import create_rollout_worker_group, create_trainer_worker_group
from tests.checkpoint_engine.mock_sgl_utils import create_rollout_wg_sglang, create_trainer_worker_group
from verl.checkpoint_engine import CheckpointEngineManager
from verl.single_controller.ray.base import (
    RayResourcePool,
    split_resource_pool,
)
from verl.utils.device import get_device_name
from verl.utils.ray_utils import auto_await
from verl.workers.config import CheckpointEngineConfig, HFModelConfig, RolloutConfig


async def test_mooncake_checkpoint_engine(
    rebuild_group,
    num_trainer,
    num_rollout,
    device,
    num_nodes=1,
    num_gpus_per_node=4,
    check_allclose=True,
    model_path="Qwen/Qwen3-4B-Thinking-2507",
):
    # model_path = os.path.expanduser(model_path)
    ray.init(
        runtime_env={
            "env_vars": {
                # "ASCEND_USE_SHORT_CONNECTION": "1",
                "VERL_LOGGING_LEVEL": "DEBUG",
            }
        }
    )

    # initialize config
    backend = "cxi_sharded"
    checkpoint_engine_config_trainer = CheckpointEngineConfig(
        backend=backend, update_weights_bucket_megabytes=2048, engine_kwargs={backend: {"device": device, "rebuild_group": rebuild_group, "is_trainer": True}}
    )
    checkpoint_engine_config_rollout = CheckpointEngineConfig(
        backend=backend, update_weights_bucket_megabytes=2048, engine_kwargs={backend: {"device": device, "rebuild_group": rebuild_group, "is_trainer": False}}
    )
    model_config = HFModelConfig(path=model_path, use_remove_padding=True)
    rollout_config = RolloutConfig(name="sglang", 
                                   checkpoint_engine=checkpoint_engine_config_rollout, 
                                   tensor_model_parallel_size=2,
                                   enforce_eager=True,
                                   gpu_memory_utilization=0.2,
                                   )

    # create trainer and rollout worker group
    resource_pool = RayResourcePool(process_on_nodes=[num_gpus_per_node] * num_nodes, max_colocate_count=1)
    resource_pool.get_placement_groups(device_name=get_device_name())
    trainer_pool, rollout_pool = split_resource_pool(resource_pool, [num_trainer, num_rollout])
    print(f"trainer_pool={trainer_pool}, rollout_pool={rollout_pool}")
    trainer = create_trainer_worker_group(trainer_pool, model_config, checkpoint_engine_config_trainer)
    trainer.reset()
    rollout, replicas = await create_rollout_wg_sglang(rollout_pool, model_config, rollout_config, check_allclose)

    # create checkpoint engine manager
    checkpoint_manager = CheckpointEngineManager(config=checkpoint_engine_config_trainer, trainer=trainer, replicas=replicas)
    for _ in range(4):
        await checkpoint_manager.update_weights()
        rollout.check_weights()


    ray.shutdown()

if __name__ == "__main__":
    import asyncio

    asyncio.run(test_mooncake_checkpoint_engine(
        rebuild_group=False,
        num_trainer=2,
        num_rollout=2,
        num_gpus_per_node=4,
        device="cuda"
    ))


