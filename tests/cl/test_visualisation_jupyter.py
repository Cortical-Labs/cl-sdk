import inspect
from pathlib import Path

import cl.visualisation.jupyter as jupyter
from cl.visualisation.visualisation import (
    create_iframe_visualiser,
    create_visualiser,
)
from IPython import display as ipython_display


def test_ssh_tunnel_port_is_not_an_explicit_visualisation_parameter():
    for function in (
        create_iframe_visualiser,
        create_visualiser,
        jupyter.display_visualiser,
        jupyter.show_activity,
    ):
        assert 'ssh_tunnel_port' not in inspect.signature(function).parameters
        assert any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in inspect.signature(function).parameters.values()
        )


def test_display_visualiser_forwards_ssh_tunnel_port(monkeypatch):
    calls = []
    monkeypatch.setattr(
        jupyter,
        'create_visualiser',
        lambda *args, **kwargs: calls.append((args, kwargs)) or '<div></div>',
    )
    monkeypatch.setattr(ipython_display, 'display', lambda value: None)

    jupyter.display_visualiser(Path('custom.mjs'), ssh_tunnel_port=8766)

    assert calls[0][1]['ssh_tunnel_port'] == 8766


def test_show_activity_forwards_ssh_tunnel_port_without_query_parameter(monkeypatch):
    calls = []
    monkeypatch.setattr(jupyter, 'is_simulator', lambda: False)
    monkeypatch.setattr(
        jupyter,
        'create_iframe_visualiser',
        lambda **kwargs: calls.append(kwargs) or '<iframe></iframe>',
    )
    monkeypatch.setattr(ipython_display, 'display', lambda value: None)

    jupyter.show_activity(ssh_tunnel_port=8766, selectedChannel=3)

    assert calls[0]['ssh_tunnel_port'] == 8766
    assert 'selectedChannel=3' in calls[0]['iframe_url']
    assert 'ssh_tunnel_port' not in calls[0]['iframe_url']
