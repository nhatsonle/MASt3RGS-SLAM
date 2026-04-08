def create_gaussian_shared_state(manager):
    return {
        "mapper_alive": manager.Value("i", 0),
        "num_gaussians": manager.Value("i", 0),
    }
