# Treasure Maze

I trained a deep Q-learning agent to reach a treasure from any open starting cell in an 8 × 8 maze. The key question was how to tell when it had learned more than a few easy routes.

[Explore the notebook](Samim_Fnu_ProjectTwo.ipynb) · [See the maze and final route](https://samimdawood.dev/projects/treasure-maze/)

## How I tested the agent

The saved run stopped at **epoch 229**. To finish, the agent had to win 32 games in a row and then reach the goal from every starting cell in `qmaze.free_cells`. During that second check, it always chose the move with the highest predicted value. The result covers one fixed maze. Performance on new layouts remains untested.

## Inside the training loop

I implemented `qtrain` in the CS 370 starter notebook. The course supplied `TreasureMaze` for the environment and `GameExperience` for experience replay.

1. Start each game at a random free cell. Choose a random legal move with probability `epsilon`, otherwise use the network's prediction.
2. Store the previous state, action, reward, next state and game status. The saved run used a replay capacity of 512 transitions and requested 32 samples per update.
3. Fit the Keras network, track the rolling win rate and reduce exploration from 10% to 5% once that rate exceeds 90%. Run `completion_check` after a full winning streak.

## Inspect or rerun

Open the notebook on GitHub to inspect the training log and plots. To rerun it, place the course files `TreasureMaze.py` and `GameExperience.py` next to the notebook. They are separate course materials. Use a Jupyter environment with NumPy, Matplotlib and the legacy Keras imports shown in the first code cell. The saved run used Python 3.7.4 and a TensorFlow backend.

The training cell passes `epochs=1000`, but `qtrain` reads `n_epoch` and defaults to 15,000. To cap a new run at 1,000 games, use this call in that cell.

```python
model = build_model(maze)
qtrain(model, maze, n_epoch=1000, max_memory=8 * maze.size, data_size=32)
```

## Reflection

### Project Overview and My Contributions

For this project, I worked on building and training a pirate intelligent agent using reinforcement learning concepts. I was provided with starter code that defined the structure of the environment by the TreasureMaze class and the experience replay system by the GameExperience class. From there, I completed the qtrain function, which implements the training loop. This included resetting the maze, managing exploration and exploitation through the epsilon parameter, storing episodes in memory, and training the neural network using experience replay. I also worked on refining the stopping conditions, tracking win rates, and ensuring the agent improved over time by balancing exploration with learning from past states.

### What do computer scientists do and why does it matter?

Looking at the broader field of computer science, I now better understand that computer scientists are problem-solvers who use abstraction, algorithms, and data to create solutions that matter in real-world contexts. In this project, reinforcement learning was not just an abstract concept. It was applied to train an agent to make decisions and adapt over time. This reflects the idea that computer scientists build tools, systems, and models that can learn, optimize, and ultimately serve human needs in complex environments.

### How do I approach a problem as a computer scientist?

As a computer scientist, I approach problems methodically. I break down large challenges into smaller components, study the underlying algorithms, and then iterate through testing and refining solutions. For example, when my agent was not improving, I reviewed the balance between exploration and exploitation, adjusted the memory size, and evaluated the network training process. This process of diagnosing, experimenting, and honing reflects the iterative mindset that computer science demands.

### What are my ethical responsibilities to the end user and the organization?

This project highlighted my ethical responsibilities to end users and organizations. Intelligent systems can be powerful, but they must be designed responsibly. It is my responsibility to ensure that the algorithms I build are transparent, fair, and serve the intended purpose without unintended harm. Whether in reinforcement learning agents, neural networks, or any other domain, the end users' trust depends on ethical design choices. Reflecting on this project, I see how the concepts I learned about reinforcement learning, neural networks, and responsible implementation connect directly to my growth as a computer scientist and the values that guide the field.
