cd /Users/apple/Documents/final/level15_gap
for b in b005 b0; do
  until kaggle kernels push -p rec/$b 2>&1 | grep -q "successfully"; do sleep 120; done; echo pushed $b
done
