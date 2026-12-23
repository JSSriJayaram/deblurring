D=/Users/apple/Documents/final/blind/slides; open -g -a Keynote $D/Blind_Deblurring_Thursday.pptx; sleep 25
osascript -e 'with timeout of 200 seconds' -e 'tell application "Keynote"' -e "export front document to POSIX file \"$D/check.pdf\" as PDF" -e 'close front document saving no' -e 'quit' -e 'end tell' -e 'end timeout'
