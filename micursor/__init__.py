"""Real-time motor-imagery cursor control (BCI Competition IV 2a, LSL, Riemannian/EEGNet)."""


def quiet_lsl() -> None:
    """Silence liblsl's INFO logging and IPv6 warnings (call before creating streams)."""
    try:
        import pylsl
        pylsl.set_config_content("[log]\nlevel = -2\n[ports]\nIPv6 = disable\n")
    except Exception:
        pass
