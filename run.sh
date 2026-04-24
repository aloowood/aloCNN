#!/bin/bash
mkdir -p bin
javac -d bin src/com/muhsin/aloCNN/*.java
java -Xss8m -Xmx512m -cp bin Main "$@"