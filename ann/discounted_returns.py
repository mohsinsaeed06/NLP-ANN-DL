"""Compute a discounted return for each time step in a reward sequence.

Run with python -m ann.discounted_returns.
Test with python -m doctest ann/discounted_returns.py.
"""

from math import isfinite


def discounted_returns(rewards, gamma, *, terminals=None, bootstrap=0.0):
    """Return G[t] for every transition, in chronological order.

    rewards[t] is received immediately after leaving state t. If that
    transition ends an episode, G[t] is just rewards[t]. Otherwise
    G[t] = rewards[t] + gamma * G[t+1]. Use bootstrap for the value
    after the last transition when the observed episode is incomplete.

    >>> discounted_returns([1, 2, 3], 0.5)
    [2.75, 3.5, 3.0]
    >>> discounted_returns([1, -2, 4], 0)
    [1.0, -2.0, 4.0]
    >>> discounted_returns([1, -2, 4], 1)
    [3.0, 2.0, 4.0]
    >>> discounted_returns([1, 2, 8], 0.5, terminals=[False, True, False], bootstrap=4)
    [2.0, 2.0, 10.0]
    >>> discounted_returns(iter([2, 4]), 0.5, terminals=[False, True], bootstrap=100)
    [4.0, 4.0]
    >>> discounted_returns([1, 2], 0.5, terminals=[True])
    Traceback (most recent call last):
    ...
    ValueError: Supply one boolean terminal flag per reward
    >>> discounted_returns([1], 1.2)
    Traceback (most recent call last):
    ...
    ValueError: gamma must be between 0 and 1
    >>> discounted_returns([1e308, 1e308], 1)
    Traceback (most recent call last):
    ...
    ValueError: Discounted return overflowed
    """
    rewards = list(rewards)
    if not rewards or not all(map(isfinite, rewards)):
        raise ValueError("Supply a nonempty sequence of finite rewards")
    if isinstance(gamma, bool) or not isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError("gamma must be between 0 and 1")
    if not isfinite(bootstrap):
        raise ValueError("bootstrap must be finite")
    flags = [False] * len(rewards) if terminals is None else list(terminals)
    if len(flags) != len(rewards) or any(type(flag) is not bool for flag in flags):
        raise ValueError("Supply one boolean terminal flag per reward")

    future = float(bootstrap)
    returns = [0.0] * len(rewards)
    for t in range(len(rewards) - 1, -1, -1):
        if flags[t]:
            future = 0.0
        future = rewards[t] + gamma * future
        if not isfinite(future):
            raise ValueError("Discounted return overflowed")
        returns[t] = future
    return returns


if __name__ == "__main__":
    rewards = [2, -1, 4, 1, 3]
    terminals = [False, False, True, False, True]
    for gamma in (0.0, 0.5, 1.0):
        values = discounted_returns(rewards, gamma, terminals=terminals)
        print(f"Discount factor {gamma}")
        print("State   Reward   Terminal   Return")
        for t, (r, done, g) in enumerate(zip(rewards, terminals, values)):
            print(f"S{t:<6} {r:6}   {str(done):8}   {g:6.2f}")
