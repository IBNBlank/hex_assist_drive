#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-07-31
################################################################

from .generate import generate_all

if __name__ == "__main__":
    for path in generate_all():
        print(f"wrote {path}")
