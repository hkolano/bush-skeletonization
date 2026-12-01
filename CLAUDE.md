## Project Overview
I'm planning field trials to validate a blueberry cane simulator. Ground truth will come from point clouds captured with an XGrid Lixel scanner. Before the trials, I want to experiment with existing point-cloud skeletonization methods, build a reusable pipeline, and find out where the hangups will be.

## Always do
Write a docstring at the beginning of each function. 

## Never do
I want to keep track of every line of code being written, so never write more than 20 lines of code at one time.

# Directory structure
python files that are part of the pipeline go in /src. Temporary test files that will not be part of the pipeline can go in /src/utils. 