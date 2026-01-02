import random

class ReplayBuffer():
    def __init__(self_, size_ = int(1e6)):
        self_.buffer = []
        self_.size   = size_

    def add(self_, dict_):
        self_.buffer.append(dict_)

        if len(self_.buffer) >= self_.size:
            self_.buffer.pop(0)

    def sample(self_, size_):
        return random.sample(self_.buffer, min(size_, len(self_.buffer)))
    
    def __len__(self_):
        return len(self_.buffer)
    
class RolloutBuffer():
    def __init__(self_):
        self_.buffer = []

    def __len__(self_):
        return len(self_.buffer)

    def add(self_, dict_):
        self_.buffer.append(dict_)

    def get(self_, index_):
        if index_ < len(self_.buffer):
            return self_.buffer[index_]
        else:
            return None
    
    def clear(self_):
        self_.buffer = []
    