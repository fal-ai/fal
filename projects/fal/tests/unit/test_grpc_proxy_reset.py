from fal import _proxy


def test_a_sandbox_command_turns_the_grpc_proxy_on():
    _proxy.enable_grpc_env_proxy()
    assert _proxy._grpc_env_proxy is True


def test_the_switch_does_not_leak_into_the_next_test():
    # Runs after the test above: the conftest fixture resets the global.
    assert _proxy._grpc_env_proxy is False
