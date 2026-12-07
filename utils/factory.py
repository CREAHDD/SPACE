def get_model(method, args):
    if str(method).lower() != "space":
        raise ValueError
    from methods.space import SPACE

    return SPACE(args)
