import random

class ReplayBuffer():
    def __init__(
                    self,
                    size_ = 1e6
                ):
        
        self.buffer = []
        self.size   = size_

    def add(self, dict_):
        self.buffer.append(dict_)

        if len(self.buffer) > self.size:
            self.buffer.pop(0)

    def sample(self, size_):
        return random.sample(self.buffer, size_)
    
    def __len__(self):
        return len(self.buffer)
    