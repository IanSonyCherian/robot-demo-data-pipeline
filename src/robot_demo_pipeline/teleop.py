"""Keyboard teleoperation: drive the robot from the camera views and record demos.

    rdp-teleop --root data/pick_cube

Directions are as seen in the front camera (left panel):

    W / S      move away from / towards the camera
    A / D      move left / right
    R / F      move up / down
    Q / E      rotate the gripper
    Shift      hold for slow, precise moves
    Space      close / open the gripper
    Enter      save the episode
    Backspace  discard it and retry the same scene
    Esc        quit (the dataset is finalized on exit)

Recording starts with your first key press, so time spent reading the scene is not
recorded. An episode saves itself once the cube has rested in the bin for half a
second, or after 60 seconds (labelled as failed).
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cell import CAMERAS, Cell
from .collect import start_target
from .control import MAX_JOINT_STEP, IKController, limit_step
from .recorder import Recorder

SPEED = 0.15  # m/s
YAW_SPEED = 1.0  # rad/s
SLOW = 0.3  # speed factor while Shift is held
SUCCESS_HOLD_S = 0.5
MAX_EPISODE_S = 60.0
HUD_HEIGHT = 56


def command_from_keys(pressed: Callable[[int], bool], keys: dict[str, int]) -> tuple:
    """Velocity (3,) in m/s and yaw rate in rad/s from the keys currently held."""
    # The front camera looks along -x with +y to the right of the image.
    axes = {"w": (-1, 0, 0), "s": (1, 0, 0), "a": (0, -1, 0), "d": (0, 1, 0)}
    axes |= {"r": (0, 0, 1), "f": (0, 0, -1)}
    velocity = sum((np.array(v, float) for k, v in axes.items() if pressed(keys[k])), np.zeros(3))
    yaw_rate = YAW_SPEED * (pressed(keys["q"]) - pressed(keys["e"]))
    scale = SLOW if pressed(keys["shift"]) else 1.0
    return velocity * SPEED * scale, yaw_rate * scale


@dataclass
class _Episode:
    seed: int
    recording: bool = False
    steps: int = 0
    success_steps: int = 0


class TeleopSession:
    """The interactive loop. `pressed` and `events` can be swapped out for tests."""

    def __init__(
        self,
        cell: Cell,
        recorder: Recorder,
        seed_offset: int = 0,
        scale: int = 2,
        pressed: Callable[[int], bool] | None = None,
        events: Callable[[], Sequence] | None = None,
        realtime: bool = True,
    ):
        # By default SDL presents the window through its own OpenGL context, which fights
        # MuJoCo's renderer for the same GPU context: a black window or a GLX crash.
        # Our frames are plain images, so let SDL draw them in software instead.
        os.environ.setdefault("SDL_FRAMEBUFFER_ACCELERATION", "0")
        # SDL's Wayland backend has no software framebuffer, so on a Wayland desktop
        # (Ubuntu's default) open the window through XWayland instead, also when the
        # system sets SDL_VIDEODRIVER=wayland. Other choices (e.g. "dummy") are kept.
        if os.environ.get("DISPLAY") and os.environ.get("SDL_VIDEODRIVER", "") in ("", "wayland"):
            os.environ["SDL_VIDEODRIVER"] = "x11"
        import pygame

        self.pg = pygame
        pygame.display.init()  # not pygame.init(): no audio needed
        pygame.font.init()
        self.cell, self.recorder, self.seed_offset = cell, recorder, seed_offset
        self.ik = IKController(cell.model)
        self.hz = cell.config.control_hz
        self.scale = scale
        h, w = cell.config.image_height * scale, cell.config.image_width * scale
        self.screen = pygame.display.set_mode((w * len(CAMERAS), h + HUD_HEIGHT))
        pygame.display.set_caption("Robot demo teleoperation")
        self.font = pygame.font.SysFont("monospace", 18)
        self.clock = pygame.time.Clock()
        self.realtime = realtime
        self._pressed = pressed or (lambda key: pygame.key.get_pressed()[key])
        self._events = events or pygame.event.get
        self.keys = {
            "w": pygame.K_w, "s": pygame.K_s, "a": pygame.K_a, "d": pygame.K_d,
            "r": pygame.K_r, "f": pygame.K_f, "q": pygame.K_q, "e": pygame.K_e,
            "shift": pygame.K_LSHIFT,
        }  # fmt: skip
        self.saved = 0

    # ------------------------------------------------------------------ main loop

    def run(self) -> int:
        """Run episodes until Esc. Returns the number of episodes saved."""
        while self._run_episode():
            pass
        self.pg.quit()
        return self.saved

    def _run_episode(self) -> bool:
        """One episode. Returns False when the operator quits."""
        pg, cell = self.pg, self.cell
        ep = _Episode(seed=self.seed_offset + self.recorder.num_episodes)
        obs = cell.reset(ep.seed)
        q = np.array(cell.layout.arm_start)
        target = start_target(self.ik, q)
        dt = 1.0 / self.hz

        while True:
            for event in self._events():
                if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                    self.recorder.discard()
                    return False
                if event.type != pg.KEYDOWN:
                    continue
                if event.key == pg.K_SPACE:
                    target.gripper = 1.0 - target.gripper
                    ep.recording = True
                elif event.key == pg.K_RETURN and ep.steps:
                    self._save(ep)
                    return True
                elif event.key == pg.K_BACKSPACE:
                    self.recorder.discard()
                    print(f"discarded attempt on seed {ep.seed}, retrying the same scene")
                    return True

            velocity, yaw_rate = command_from_keys(self._pressed, self.keys)
            if velocity.any() or yaw_rate:
                ep.recording = True
            if not ep.recording:
                # The cell waits for the operator: no physics runs before the first key
                # press, so the recording starts exactly at the scene of its seed and
                # can be replayed from that seed alone.
                self._draw(obs, ep, target.gripper)
                if self.realtime:
                    self.clock.tick(self.hz)
                continue
            target.pos = target.pos + velocity * dt
            target.yaw += yaw_rate * dt
            target = target.clipped()

            q = limit_step(q, self.ik.solve(q, target), MAX_JOINT_STEP)
            action = np.r_[q, target.gripper].astype(np.float32)
            q = action[:7].astype(float)
            if ep.recording:
                self.recorder.add(obs, action)
                ep.steps += 1
            obs = cell.step(action)

            ep.success_steps = ep.success_steps + 1 if cell.is_success() else 0
            self._draw(obs, ep, target.gripper)
            if ep.recording and (
                ep.success_steps >= SUCCESS_HOLD_S * self.hz or ep.steps >= MAX_EPISODE_S * self.hz
            ):
                self._save(ep)
                return True
            if self.realtime:
                self.clock.tick(self.hz)

    def _save(self, ep: _Episode) -> None:
        success = self.cell.is_success()
        index = self.recorder.save(ep.seed, "teleop", success, self.cell.layout.to_dict())
        self.saved += 1
        result = "success" if success else "FAILED"
        print(f"saved episode {index} (seed {ep.seed}): {result}, {ep.steps} frames")

    # -------------------------------------------------------------------- display

    def _draw(self, obs: dict, ep: _Episode, gripper: float) -> None:
        pg = self.pg
        h = self.cell.config.image_height * self.scale
        w = self.cell.config.image_width * self.scale
        for i, cam in enumerate(CAMERAS):
            surface = pg.surfarray.make_surface(obs[cam].swapaxes(0, 1))
            self.screen.blit(pg.transform.scale(surface, (w, h)), (i * w, 0))

        pg.draw.rect(self.screen, (20, 20, 24), (0, h, w * len(CAMERAS), HUD_HEIGHT))
        status = f"REC {ep.steps / self.hz:4.1f}s" if ep.recording else "ready - press a key"
        line1 = (
            f"episode {self.recorder.num_episodes}  seed {ep.seed}  {status}  "
            f"gripper {'CLOSED' if gripper > 0.5 else 'open'}  saved {self.saved}"
        )
        line2 = (
            "WASD move  R/F up/down  Q/E rotate  Shift slow  "
            "Space grip  Enter save  Bksp retry  Esc quit"
        )
        colour = (255, 90, 90) if ep.recording else (200, 200, 200)
        self.screen.blit(self.font.render(line1, True, colour), (10, h + 6))
        self.screen.blit(self.font.render(line2, True, (150, 150, 150)), (10, h + 30))
        pg.display.flip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Record demos by keyboard teleoperation.",
        epilog=__doc__.split("\n\n", 2)[2],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--root", type=Path, default=Path("data/pick_cube"))
    parser.add_argument("--repo-id", default="local/pick_cube")
    parser.add_argument("--seed-offset", type=int, default=0, help="episode seed = offset + index")
    parser.add_argument("--scale", type=int, default=2, help="window size multiplier")
    args = parser.parse_args()

    with Cell() as cell, Recorder(args.root, args.repo_id, cell) as recorder:
        saved = TeleopSession(cell, recorder, args.seed_offset, args.scale).run()
    print(f"{saved} episodes saved to {args.root}")


if __name__ == "__main__":
    main()
