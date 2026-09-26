#!/usr/bin/env python3

import signal as sg
sg.signal(sg.SIGINT, sg.SIG_DFL)

import os
import sys
sys.path.append ( \
                    os.path.split   ( \
                                        os.path.dirname(sys.path[0])
                                    )[0]
                )

class AverageMeter():
	def __init__(self):
		self.reset()

	def reset(self):
		self.value   = 0
		self.average = 0
		self.total   = 0
		self.count   = 0

	def update(self, value_, w_ = 1):
		self.value   = value_
		self.total  += value_*w_
		self.count  += w_
		self.average = self.total/self.count
