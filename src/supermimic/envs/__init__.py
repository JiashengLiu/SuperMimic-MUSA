"""Environment layer: mjlab ManagerBasedRlEnv configured for SuperMimic."""

__all__ = ["SuperMimicEnvCfgArgs", "make_env", "make_env_cfg"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    from supermimic.envs import tracking_env_cfg

    return getattr(tracking_env_cfg, name)
