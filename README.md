# TreasureHuntGame
RL LAB ASSIGNMENT 04 - Treasure Hunt using Q-Learning
=====================================================

HOW TO RUN
1. Install Python 3.8 or newer.
2. Open a terminal / command prompt in this folder and run:
       pip install -r requirements.txt
       python treasure_hunt_qlearning.py
3. Training takes about 10-30 seconds. These files are created in this folder:
       qlearning_reward_graph.png   -> reward / success rate / steps / epsilon graphs
       qlearning_policy_map.png     -> learned policy (arrows) with and without key
       qlearning_demo_path.png      -> route of the trained agent
       qlearning_demo_game.txt      -> step-by-step demo game (text board)

GAME SUMMARY
- Map 6x6: S=start, #=wall, P=pit, K=key, T=treasure chest (needs key)
- State  : (row, column, has_key)
- Actions: UP, DOWN, LEFT, RIGHT
- Rewards: step -1, wall bump -2, key +30, pit -50 (game over), treasure +100 (game over)

ALGORITHM
- Q-Learning:  Q(s,a) <- Q(s,a) + alpha * [ r + gamma * max Q(s',a') - Q(s,a) ]
- alpha = 0.1, gamma = 0.95, 6000 episodes
- epsilon-greedy, epsilon decays linearly from 1.0 to 0.02

RESULTS (300 test episodes)
- Random agent     : success 0%,   fell in pit 88.7%, avg reward -89.7
- Q-Learning agent : success 100%, fell in pit 0%,    avg reward +120 (10 moves = shortest path)

PRESENTATION ORDER
1. Explain game, states, actions, rewards
2. Show the Q-Learning update line in code (function run_episode)
3. Run the code live and show training progress
4. Show reward graph -> policy map -> demo path
5. Conclusion: trained agent always reaches the treasure via the shortest route
