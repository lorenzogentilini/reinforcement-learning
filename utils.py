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
	def __init__(self_):
		self_.reset()

	def reset(self_):
		self_.value   = 0
		self_.average = 0
		self_.total   = 0
		self_.count   = 0

	def update(self_, value_, w_ = 1):
		self_.value   = value_
		self_.total  += value_*w_
		self_.count  += w_
		self_.average = self_.total/self_.count
