#!/bin/bash
# NOTE: Grouping should be done manually
{
  echo "total,kernel1,kernel2,comp,write,calc,read,release"
  cat results.log | grep Stopwatch | sed 's/Time://g;s/kernel1//g;s/kernel2//g;s/:/,/g;s/[^0-9,]//g'
} &> results.csv

