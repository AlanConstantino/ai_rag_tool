"""Keyboard monitoring for graceful shutdown."""
from __future__ import annotations

import sys
import threading
import select
from typing import Callable


class KeyboardMonitor:
    """Monitor for keyboard input to allow graceful shutdown."""

    def __init__(self, on_quit: Callable[[], None] | None = None):
        """
        Initialize keyboard monitor.

        Args:
            on_quit: Callback to invoke when quit key is pressed
        """
        self.on_quit = on_quit
        self._stop_event = threading.Event()
        self._quit_requested = threading.Event()
        self._thread: threading.Thread | None = None
        self._old_settings = None

    @property
    def quit_requested(self) -> bool:
        """Check if quit was requested."""
        return self._quit_requested.is_set()

    def request_quit(self):
        """Request a quit (can be called from signal handler)."""
        self._quit_requested.set()
        if self.on_quit:
            self.on_quit()

    def start(self):
        """Start monitoring keyboard in background thread."""
        if sys.platform == 'win32':
            self._thread = threading.Thread(target=self._monitor_windows, daemon=True)
        else:
            self._thread = threading.Thread(target=self._monitor_unix, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop monitoring."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        self._restore_terminal()

    def _monitor_unix(self):
        """Monitor keyboard on Unix-like systems."""
        import termios
        import tty

        try:
            # Save terminal settings
            fd = sys.stdin.fileno()
            self._old_settings = termios.tcgetattr(fd)

            # Set terminal to raw mode (non-blocking)
            tty.setcbreak(fd)

            while not self._stop_event.is_set():
                # Check if input is available (non-blocking)
                if select.select([sys.stdin], [], [], 0.1)[0]:
                    char = sys.stdin.read(1)
                    if char:
                        # Check for quit keys: q, Q, ESC (27)
                        if char.lower() == 'q' or ord(char) == 27:
                            self.request_quit()
                            break
                        # Also handle Ctrl+C (3)
                        if ord(char) == 3:
                            self.request_quit()
                            break

        except Exception:
            pass
        finally:
            self._restore_terminal()

    def _monitor_windows(self):
        """Monitor keyboard on Windows."""
        try:
            import msvcrt

            while not self._stop_event.is_set():
                if msvcrt.kbhit():
                    char = msvcrt.getch()
                    # Check for quit keys
                    if char in (b'q', b'Q', b'\x1b', b'\x03'):  # q, Q, ESC, Ctrl+C
                        self.request_quit()
                        break
                else:
                    self._stop_event.wait(0.1)

        except Exception:
            pass

    def _restore_terminal(self):
        """Restore terminal settings on Unix."""
        if self._old_settings is not None:
            try:
                import termios
                fd = sys.stdin.fileno()
                termios.tcsetattr(fd, termios.TCSADRAIN, self._old_settings)
            except Exception:
                pass
            self._old_settings = None


class StopFlag:
    """Thread-safe stop flag for coordinating shutdown."""

    def __init__(self):
        self._flag = threading.Event()

    def set(self):
        """Set the stop flag."""
        self._flag.set()

    def is_set(self) -> bool:
        """Check if stop is requested."""
        return self._flag.is_set()

    def clear(self):
        """Clear the stop flag."""
        self._flag.clear()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for the flag to be set."""
        return self._flag.wait(timeout)
