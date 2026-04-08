def create_gaussian_shared_state(manager):
    return {
        "mapper_alive": manager.Value("i", 0),
        "num_gaussians": manager.Value("i", 0),
        "train_steps": manager.Value("i", 0),
        "prune_events": manager.Value("i", 0),
        "last_loss": manager.Value("d", -1.0),
    }
