def pytest_configure(config):
    config.addinivalue_line("markers", "slow: end-to-end run of the Part (d) driver (about a minute on CPU)")
