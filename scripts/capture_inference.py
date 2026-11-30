"""Observe the pinned upstream forward pass without changing its arithmetic.

This command-line integration is single-threaded: infer.softor is temporarily
wrapped while forward runs and always restored. No upstream files are edited.
"""

import torch


def capture_forward(model, image, *, capture_detector_rows=False):
    import infer
    from torch_utils import logsumexp

    events, observed, handles = [], {}, []
    original = infer.softor

    def copy(value):
        return value.detach().cpu().clone()

    def observe(name):
        def hook(module, inputs, output):
            observed[name] = copy(output)
        return hook

    def observe_detector_rows(module, inputs):
        observed['detector_rows'] = copy(inputs[0])

    def softor(xs, dim=0, gamma=0.01):
        output = original(xs, dim=dim, gamma=gamma)
        inputs = xs if torch.is_tensor(xs) else torch.stack(xs, dim)
        unnormalized = gamma * logsumexp(inputs * (1 / gamma), dim=dim)
        denominator = max(1.0, float(unnormalized.max()))
        events.append({'inputs': copy(inputs), 'output': copy(output),
                       'axis': dim, 'gamma': gamma, 'denominator': denominator})
        return output

    try:
        handles = [model.pm.register_forward_hook(observe('Z')),
                   model.fc.register_forward_hook(observe('V0'))]
        if capture_detector_rows:
            handles.append(model.pm.preprocess.register_forward_pre_hook(observe_detector_rows))
        infer.softor = softor
        with torch.no_grad():
            output = model(image)
    finally:
        infer.softor = original
        for handle in handles:
            handle.remove()

    im = model.im
    weights = torch.softmax(copy(im.W), 1)
    current = observed['V0']
    steps, position = [], 0

    def equal(actual, expected):
        if not torch.allclose(actual, expected, atol=1e-7, rtol=1e-6):
            raise ValueError('Captured execution failed numerical replay')

    def take():
        nonlocal position
        event = events[position]
        position += 1
        equal(event['output'], original(event['inputs'], dim=event['axis'], gamma=event['gamma']))
        return event

    for t in range(im.infer_step):
        step = {'V': current, 'learned': [], 'background': []}
        for indices in im.I.cpu():
            event = take()
            equal(event['inputs'], current[:, indices].prod(dim=-1))
            step['learned'].append(event)
        q = torch.stack([event['output'] for event in step['learned']], 0)
        expanded = weights.unsqueeze(-1).unsqueeze(-1).expand(im.m, im.C, *current.shape)
        h = torch.sum(expanded * q.unsqueeze(0).expand_as(expanded), dim=1)
        step['slots'] = take()
        equal(step['slots']['inputs'], h)
        sources = [current, step['slots']['output']]
        if im.I_bk is not None:
            for indices in im.I_bk.cpu():
                event = take()
                equal(event['inputs'], current[:, indices].prod(dim=-1))
                step['background'].append(event)
            step['background_or'] = take()
            equal(step['background_or']['inputs'],
                  torch.stack([e['output'] for e in step['background']], 0))
            sources.append(step['background_or']['output'])
        step['update'] = take()
        equal(step['update']['inputs'], torch.stack(sources, dim=1))
        current = step['update']['output']
        steps.append(step)
    equal(current, output.cpu())
    if position != len(events):
        raise ValueError('Unexpected operations in captured inference')
    return output, {**observed, 'VT': copy(output),
                    'I': copy(im.I), 'I_bk': copy(im.I_bk) if im.I_bk is not None else None,
                    'W': copy(im.W), 'weights': weights, 'steps': steps,
                    'atoms': [str(a) for a in model.atoms],
                    'clauses': [str(c) for c in model.clauses],
                    'numerical_trace_verified': True}
