#!/bin/bash
ulimit -n 500000; cd /content/fcwx
R() { n=$1; i=$2; shift 2; python3 -u vnrun.py run --name $n --init $i "$@" > /root/vnft_${n}.out 2>&1; }
while [ ! -f /root/out_vnft/AplusVN_alert_vntest.json ]; do sleep 15; done
BE=$(python3 -c "import json;print(json.load(open('/root/out_vnft/AplusVN_alert.json'))['epoch'])")
BEST=/root/out_vnft/AplusVN_alert.pt
if [ "$BE" = "6" ]; then
  FCW_ALERT=1 R AplusVN_alert2 /root/out_vnft/AplusVN_alert.pt --epochs 14 --patience 3
  S1=$(python3 -c "import json;print(json.load(open('/root/out_vnft/AplusVN_alert.json'))['score'])")
  S2=$(python3 -c "import json;print(json.load(open('/root/out_vnft/AplusVN_alert2.json'))['score'])")
  if python3 -c "import sys;sys.exit(0 if $S2>$S1 else 1)"; then BEST=/root/out_vnft/AplusVN_alert2.pt; fi
fi
cp $BEST /root/out_vnft/AplusVN_alert_final.pt; echo "SAVED /root/out_vnft/AplusVN_alert_final.pt (from $BEST)" | tee -a /root/vnft_AplusVN_alert.log
while [ ! -f /root/x224/.done ]; do sleep 20; done
FCW_ALERT=1 R AplusVN_all /root/out_vnft/AplusVN_alert_final.pt --ext --epochs 20 --patience 3
FCW_ALERT=1 R AVN_alert /root/versionA_final.pt
FCW_ALERT=0 R AplusVN_ctrl /root/versionAplus_final.pt
echo CHAIN DONE > /root/chainVN.done
