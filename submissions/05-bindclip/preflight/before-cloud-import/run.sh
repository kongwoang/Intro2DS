#!/usr/bin/env bash
# Command record. These commands were issued individually from PowerShell;
# paths use forward slashes accepted by both Git and Python on this host.
git switch -c sub/05-bindclip
git clone https://github.com/anjie-qiao/BindCLIP.git D:/LEARN/bindclip-upstream
git -C D:/LEARN/bindclip-upstream rev-parse HEAD
python submissions/05-bindclip/code/preflight.py D:/LEARN/bindclip-upstream
