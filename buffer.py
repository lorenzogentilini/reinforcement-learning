import random

class ReplayBuffer():
    def __init__(self, size_ = int(1e6)):
        self.buffer = []
        self.size   = size_

    def add(self, dict_):
        self.buffer.append(dict_)

        if len(self.buffer) >= self.size:
            self.buffer.pop(0)

    def sample(self, size_):
        return random.sample(self.buffer, min(size_, len(self.buffer)))
    
    def __len__(self):
        return len(self.buffer)
    
class RolloutBuffer():
    def __init__(self):
        self.buffer = []

    def __len__(self):
        return len(self.buffer)

    def add(self, dict_):
        self.buffer.append(dict_)

    def get(self, index_):
        if index_ < len(self.buffer):
            return self.buffer[index_]
        else:
            return None
    
    def clear(self):
        self.buffer = []
    