# Copyright 2025 Meituan Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Replay buffer for fully-async RL: samples are retained after trainer consumption."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import Any

import ray
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


@ray.remote(num_cpus=2, max_concurrency=20)
class ReplayBuffer:
    """
    Ring buffer between Rollouter and Trainer.

    Unlike MessageQueue, ``sample_batch`` returns samples without removing them so
    the trainer can reuse stale experience across multiple updates.
    """

    def __init__(self, config: DictConfig, max_buffer_size: int = 1000):
        self.config = config
        if max_buffer_size is None:
            raise ValueError(f"max_buffer_size cannot be None, got: {max_buffer_size}")
        self.max_buffer_size = int(max_buffer_size)
        self.buffer: deque[Any] = deque(maxlen=self.max_buffer_size)

        self.val_queue: deque[Any] = deque()
        self.running = True

        self._lock = asyncio.Lock()
        self._consumer_condition = asyncio.Condition(self._lock)

        self.total_produced = 0
        self.total_evicted = 0
        self.total_sampled = 0
        self.sample_cursor = 0

        print(f"[ReplayBuffer] initialized with max_buffer_size={max_buffer_size}")

    async def put_sample(self, sample: Any) -> bool:
        """Append a sample. Evict oldest only when the buffer is full."""
        if sample is None:
            async with self._lock:
                self.running = False
                self._consumer_condition.notify_all()
            logger.info("ReplayBuffer received termination signal")
            return True

        async with self._lock:
            is_drop = False
            if len(self.buffer) >= self.max_buffer_size:
                self.buffer.popleft()
                self.total_evicted += 1
                is_drop = True
                if self.sample_cursor > 0:
                    self.sample_cursor -= 1
                logger.warning("ReplayBuffer full, evicted oldest sample")

            self.buffer.append(sample)
            self.total_produced += 1
            self._consumer_condition.notify_all()

            if self.total_produced % 100 == 0:
                print(
                    f"[ReplayBuffer] stats: produced={self.total_produced}, "
                    f"buffer_size={len(self.buffer)}, evicted={self.total_evicted}"
                )
            return not is_drop

    async def put_samples(self, samples: list[Any]) -> list[bool]:
        """Append multiple samples in one lock acquisition."""
        if not samples:
            return []

        results = []
        async with self._lock:
            for sample in samples:
                is_drop = False
                if len(self.buffer) >= self.max_buffer_size:
                    self.buffer.popleft()
                    self.total_evicted += 1
                    is_drop = True
                    if self.sample_cursor > 0:
                        self.sample_cursor -= 1
                self.buffer.append(sample)
                self.total_produced += 1
                results.append(not is_drop)

            self._consumer_condition.notify_all()
            if self.total_produced % 100 < len(samples):
                print(
                    f"[ReplayBuffer] stats: produced={self.total_produced}, "
                    f"buffer_size={len(self.buffer)}, evicted={self.total_evicted}"
                )
        return results

    async def sample_batch(self, num_samples: int) -> tuple[list[Any], dict[str, Any]]:
        """Sample ``num_samples`` entries without removing them (round-robin)."""
        async with self._lock:
            stats = self._statistics_unlocked()
            if num_samples <= 0 or len(self.buffer) == 0:
                return [], stats

            n = min(num_samples, len(self.buffer))
            samples = []
            buf_len = len(self.buffer)
            for _ in range(n):
                samples.append(self.buffer[self.sample_cursor % buf_len])
                self.sample_cursor = (self.sample_cursor + 1) % buf_len
                self.total_sampled += 1

            stats = self._statistics_unlocked()
            return samples, stats

    async def get_sample(self) -> tuple[Any | None, int]:
        """Backward-compatible API: sample one entry without removing it."""
        samples, _ = await self.sample_batch(1)
        if samples:
            return samples[0], len(self.buffer)
        if not self.running:
            return None, 0
        return None, 0

    async def get_queue_size(self) -> int:
        async with self._lock:
            return len(self.buffer)

    def _statistics_unlocked(self) -> dict[str, Any]:
        buffer_size = len(self.buffer)
        total_reuse = max(0, self.total_sampled - self.total_produced)
        return {
            "queue_size": buffer_size,
            "buffer_size": buffer_size,
            "total_produced": self.total_produced,
            "total_sampled": self.total_sampled,
            "total_evicted": self.total_evicted,
            "total_reuse": total_reuse,
            "max_queue_size": self.max_buffer_size,
            "max_buffer_size": self.max_buffer_size,
            "running": self.running,
            "replay/reuse_count": total_reuse,
            "replay/sample_cursor": self.sample_cursor,
        }

    async def get_statistics(self) -> dict[str, Any]:
        async with self._lock:
            return self._statistics_unlocked()

    async def clear_queue(self):
        async with self._lock:
            cleared_count = len(self.buffer)
            self.buffer.clear()
            self.sample_cursor = 0
            logger.info(f"Cleared {cleared_count} samples from replay buffer")

    async def shutdown(self):
        async with self._lock:
            self.running = False
            self._consumer_condition.notify_all()
        logger.info("ReplayBuffer shutdown")

    async def get_memory_usage(self) -> dict:
        async with self._lock:
            import sys

            sample_count = len(self.buffer)
            total_size = 0
            if sample_count > 0:
                try:
                    total_size = sys.getsizeof(self.buffer[0]) * sample_count
                except Exception:
                    total_size = sample_count * 15000

            return {
                "queue_samples": sample_count,
                "estimated_memory_bytes": total_size,
                "estimated_memory_mb": total_size / (1024 * 1024),
            }

    async def put_validate(self, data):
        async with self._lock:
            self.val_queue.append(data)

    async def get_validate(self):
        async with self._lock:
            if self.val_queue:
                return self.val_queue.popleft()
            return None


class ReplayBufferClient:
    """Async client for ReplayBuffer with the same surface as MessageQueueClient."""

    def __init__(self, buffer_actor: Any):
        self.queue_actor = buffer_actor

    async def put_sample(self, sample: Any) -> bool:
        future = self.queue_actor.put_sample.remote(sample)
        return await asyncio.wrap_future(future.future())

    async def put_samples(self, samples: list[Any]) -> list[bool]:
        future = self.queue_actor.put_samples.remote(samples)
        return await asyncio.wrap_future(future.future())

    async def put_validate(self, data: Any) -> bool:
        future = self.queue_actor.put_validate.remote(data)
        return await asyncio.wrap_future(future.future())

    def get_validate_sync(self) -> Any | None:
        return ray.get(self.queue_actor.get_validate.remote())

    async def get_sample(self) -> Any | None:
        future = self.queue_actor.get_sample.remote()
        return await asyncio.wrap_future(future.future())

    async def sample_batch(self, num_samples: int) -> tuple[list[Any], dict[str, Any]]:
        future = self.queue_actor.sample_batch.remote(num_samples)
        return await asyncio.wrap_future(future.future())

    def sample_batch_sync(self, num_samples: int) -> tuple[list[Any], dict[str, Any]]:
        return ray.get(self.queue_actor.sample_batch.remote(num_samples))

    async def get_queue_size(self) -> int:
        future = self.queue_actor.get_queue_size.remote()
        return await asyncio.wrap_future(future.future())

    async def get_statistics(self) -> dict[str, Any]:
        future = self.queue_actor.get_statistics.remote()
        return await asyncio.wrap_future(future.future())

    async def clear_queue(self):
        future = self.queue_actor.clear_queue.remote()
        await asyncio.wrap_future(future.future())

    async def shutdown(self):
        future = self.queue_actor.shutdown.remote()
        await asyncio.wrap_future(future.future())

    async def get_memory_usage(self) -> dict:
        future = self.queue_actor.get_memory_usage.remote()
        return await asyncio.wrap_future(future.future())

    def get_sample_sync(self) -> Any | None:
        return ray.get(self.queue_actor.get_sample.remote())

    def get_statistics_sync(self) -> dict[str, Any]:
        return ray.get(self.queue_actor.get_statistics.remote())
