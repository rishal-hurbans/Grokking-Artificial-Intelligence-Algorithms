import csv
import random
import math
from pathlib import Path

# Ant Colony Optimization (ACO)
# The Ant Colony Optimization algorithm is inspired by the behavior of ants moving between destinations, dropping
# pheromones and acting on pheromones that they come across. The emergent behavior is ants converging to paths of
# least resistance.

# Set the number of attractions in the data set
# Best total distance for 5 attractions: 19
# Best total distance for 48 attractions: 33523
ATTRACTION_COUNT = 48
# Initialize the 2D matrix for storing distances between attractions
attraction_distances = []
# Read attraction distance data set store it in matrix
DATA_FILE = Path(__file__).resolve().parent / ('attractions-' + str(ATTRACTION_COUNT) + '.csv')
with open(DATA_FILE) as file:
    reader = csv.reader(file, quoting=csv.QUOTE_NONNUMERIC)
    for row in reader:
        attraction_distances.append(row)

# Set the probability of ants choosing a random attraction to visit (0.0 - 1.0)
RANDOM_ATTRACTION_FACTOR = 0.0
# Set the weight for pheromones on path for selection
ALPHA = 4
# Set the weight for heuristic of path for selection
BETA = 7


# The Ant class encompasses the idea of an ant in the ACO algorithm.
# Ants will move to different attractions and leave pheromones behind. Ants will also make a judgement about which
# attraction to visit next. And lastly, ants will have knowledge about their respective total distance travelled.
# - Memory: In the ACO algorithm, this is the list of attractions already visited.
# - Best fitness: The shortest total distance travelled across all attractions.
# - Action: Choose the next destination to visit and drop pheromones along the way.
class Ant:

    # The ant is initialized to a random attraction with no previously visited attractions
    def __init__(self):
        self.visited_attractions = []
        self.visited_attractions.append(random.randint(0, ATTRACTION_COUNT - 1))

    # Select an attraction using a random chance or ACO function
    def visit_attraction(self, pheromone_trails):
        if random.random() < RANDOM_ATTRACTION_FACTOR:
            self.visited_attractions.append(self.visit_random_attraction())
        else:
            self.visited_attractions.append(
                self.roulette_wheel_selection(self.visit_probabilistic_attraction(pheromone_trails)))

    # Select an attraction using a random chance
    def visit_random_attraction(self):
        all_attractions = set(range(0, ATTRACTION_COUNT))
        possible_attractions = sorted(all_attractions - set(self.visited_attractions))
        return possible_attractions[random.randint(0, len(possible_attractions) - 1)]

    # Calculate probabilities of visiting adjacent unvisited attractions
    def visit_probabilistic_attraction(self, pheromone_trails):
        current_attraction = self.visited_attractions[-1]
        all_attractions = set(range(0, ATTRACTION_COUNT))
        possible_indexes = sorted(all_attractions - set(self.visited_attractions))
        if not possible_indexes:
            raise ValueError('No unvisited attractions remain.')

        # Work with log(tau**alpha / distance**beta) so tiny positive trails
        # retain their relative weights instead of rounding all weights to zero.
        log_weights = []
        for attraction in possible_indexes:
            pheromones = pheromone_trails[current_attraction][attraction]
            if ALPHA == 0:
                log_pheromones = 0.0  # Ignore pheromones, including zero trails.
            elif pheromones == 0:
                log_pheromones = -math.inf
            else:
                log_pheromones = ALPHA * math.log(pheromones)
            log_weights.append(
                log_pheromones - BETA * math.log(attraction_distances[current_attraction][attraction]))

        largest_log_weight = max(log_weights)
        if largest_log_weight == -math.inf:
            # No remaining edge has a positive weight: explore uniformly.
            possible_probabilities = [1 / len(possible_indexes)] * len(possible_indexes)
        else:
            # A common scale leaves probabilities unchanged. The largest
            # scaled weight is 1, so the total cannot underflow to zero.
            weights = [math.exp(weight - largest_log_weight) for weight in log_weights]
            total_weight = math.fsum(weights)
            possible_probabilities = [weight / total_weight for weight in weights]
        return [possible_indexes, possible_probabilities, len(possible_indexes)]

    # Select an attraction using the probabilities of visiting adjacent unvisited attractions
    @staticmethod
    def roulette_wheel_selection(probabilities):
        possible_indexes = probabilities[0]
        possible_probabilities = probabilities[1]
        total = math.fsum(possible_probabilities)
        if not possible_indexes or total <= 0 or not math.isfinite(total):
            raise ValueError('Attraction probabilities must have a finite, positive total.')

        spin = random.random() * total
        cumulative = 0.0
        last_positive_index = None
        for attraction, probability in zip(possible_indexes, possible_probabilities):
            if probability > 0:
                last_positive_index = attraction
                cumulative += probability
                # Half-open intervals include a spin of zero and skip zero weights.
                if spin < cumulative:
                    return attraction
        # Rounding may leave a small gap at the end of the cumulative sum.
        return last_positive_index

    # Get the total distance travelled by this ant
    def get_distance_travelled(self):
        total_distance = 0
        for a in range(1, len(self.visited_attractions)):
            total_distance += attraction_distances[self.visited_attractions[a]][self.visited_attractions[a-1]]
        total_distance += attraction_distances[self.visited_attractions[0]][self.visited_attractions[len(self.visited_attractions) - 1]]
        return total_distance

    def print_info(self):
        print('Ant ', self.__hash__())
        print('Total attractions: ', len(self.visited_attractions))
        print('Total distance: ', self.get_distance_travelled())


# The ACO class encompasses the functions for the ACO algorithm consisting of many ants and attractions to visit
# The general lifecycle of an ant colony optimization algorithm is as follows:

# - Initialize the pheromone trails: This involves creating the concept of pheromone trails between attractions
# and initializing their intensity values.

# - Setup the population of ants: This involves creating a population of ants where each ant starts at a different
# attraction.

# - Choose the next visit for each ant: This involves choosing the next attraction to visit for each ant. This will
# happen until each ant has visited all attractions exactly once.

# - Update the pheromone trails: This involves updating the intensity of pheromone trails based on the ants’ movements
# on them as well as factoring in evaporation of pheromones.

# - Update the best solution: This involves updating the best solution given the total distance covered by each ant.

# - Determine stopping criteria: The process of ants visiting attractions repeats for a number of iterations. One
# iteration is every ant visiting all attractions exactly once. The stopping criteria determines the total number of
# iterations to run. More iterations will allow ants to make better decisions based on the pheromone trails.
class ACO:

    def __init__(self, number_of_ants_factor):
        self.number_of_ants_factor = number_of_ants_factor
        # Initialize the array for storing ants
        self.ant_colony = []
        # Initialize the 2D matrix for pheromone trails
        self.pheromone_trails = []
        # Initialize the best distance in swarm
        self.best_distance = math.inf
        self.best_ant = None

    # Initialize ants at random starting locations
    def setup_ants(self, number_of_ants_factor):
        number_of_ants = round(ATTRACTION_COUNT * number_of_ants_factor)
        self.ant_colony.clear()
        for i in range(0, number_of_ants):
            self.ant_colony.append(Ant())

    # Initialize pheromone trails between attractions
    def setup_pheromones(self):
        for r in range(0, len(attraction_distances)):
            pheromone_list = []
            for i in range(0, len(attraction_distances)):
                pheromone_list.append(1)
            self.pheromone_trails.append(pheromone_list)

    # Move all ants to a new attraction
    def move_ants(self, ant_population):
        for ant in ant_population:
            ant.visit_attraction(self.pheromone_trails)

    # Determine the best ant in the colony - after one tour of all attractions
    def get_best(self, ant_population):
        for ant in ant_population:
            distance_travelled = ant.get_distance_travelled()
            if distance_travelled < self.best_distance:
                self.best_distance = distance_travelled
                self.best_ant = ant
        return self.best_ant

    # Update pheromone trails based ant movements - after one tour of all attractions
    def update_pheromones(self, evaporation_rate):
        for x in range(0, ATTRACTION_COUNT):
            for y in range(0, ATTRACTION_COUNT):
                self.pheromone_trails[x][y] = self.pheromone_trails[x][y] * evaporation_rate
        for ant in self.ant_colony:
            pheromone_update = 1 / ant.get_distance_travelled()
            for attraction_index in range(1, len(ant.visited_attractions)):
                start_attraction = ant.visited_attractions[attraction_index - 1]
                end_attraction = ant.visited_attractions[attraction_index]
                self.pheromone_trails[start_attraction][end_attraction] += pheromone_update
            start_attraction = ant.visited_attractions[-1]
            end_attraction = ant.visited_attractions[0]
            self.pheromone_trails[start_attraction][end_attraction] += pheromone_update

    # Tie everything together - this is the main loop
    def solve(self, total_iterations, evaporation_rate):
        self.setup_pheromones()
        for i in range(0, total_iterations):
            self.setup_ants(self.number_of_ants_factor)
            for r in range(0, ATTRACTION_COUNT - 1):
                self.move_ants(self.ant_colony)
            self.update_pheromones(evaporation_rate)
            self.best_ant = self.get_best(self.ant_colony)
            print(i, ' Best distance: ', self.best_ant.get_distance_travelled())


# Set the percentage of ants based on the total number of attractions
NUMBER_OF_ANTS_FACTOR = 0.5
# Set the number of tours ants must complete
TOTAL_ITERATIONS = 10000
# Set the rate of pheromone evaporation (0.0 - 1.0)
EVAPORATION_RATE = 0.4


if __name__ == '__main__':
    aco = ACO(NUMBER_OF_ANTS_FACTOR)
    aco.solve(TOTAL_ITERATIONS, EVAPORATION_RATE)
