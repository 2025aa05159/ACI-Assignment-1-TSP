import os
import numpy as np

# Core Configuration Settings
GROUP_ID = "G030"
PROBLEM_ID = "PS14"  
INPUT_FILE = f"input{PROBLEM_ID}.txt"
OUTPUT_FILE = f"output{PROBLEM_ID}.txt"

class AntTour:
    """
    Tracks the sequence of cities visited by a single ant.
    Includes custom error handling for capacity limits and invalid city selections.
    """
    def __init__(self, max_cities):
        # Set up the tracker with a maximum city limit and an empty route history.
        self.max_cities = max_cities
        self.history = []

    def add_city(self, city):
        # Append a city to the tour while checking for invalid selections or capacity limits.
        if city < 0 or city >= self.max_cities:
            raise ValueError("Invalid city selection detected.")
        if len(self.history) >= self.max_cities:
            raise OverflowError("Tour capacity exceeded.")
        self.history.append(city)

    def pop_city(self):
        # Remove and return the last visited city from the tour tracker.
        if not self.history:
            raise IndexError("Tour is already empty.")
        return self.history.pop()
    
    def get_sequence(self):
        # Return the full list of visited cities in the order they were traveled.
        return self.history

    def current_city(self):
        # Identify the city where the ant is currently located.
        if not self.history:
            raise IndexError("No current city assigned.")
        return self.history[-1]

    def __len__(self):
        # Get the total number of cities visited in the current tour so far.
        return len(self.history)


class AntColonyOptimization:
    """
    Solves the Traveling Salesperson Problem using the Ant Colony Metaheuristic.
    """
    def __init__(self, cost_matrix, num_ants, max_epochs, alpha, beta, rho):
        # Setup the ACO solver with distance matrices, ant counts, and balancing weights.
        try:
            self.cost_matrix = np.array(cost_matrix, dtype=float)
            # Error handling for invalid matrices and malformed inputs
            if self.cost_matrix.shape[0] != self.cost_matrix.shape[1]:
                raise ValueError("The distance matrix must be square (Invalid Matrix).")
            if self.cost_matrix.shape[0] < 2:
                raise ValueError("Graph must contain at least 2 cities (Malformed Input).")
        except Exception as e:
            print(f"Initialization error: {e}")
            return

        self.num_ants = num_ants
        self.max_epochs = max_epochs
        self.alpha = alpha  # Pheromone importance weight
        self.beta = beta    # Distance heuristic importance weight
        self.rho = rho      # Evaporation rate
        self.Q = 100.0      # Updated Q Parameter
        self.num_cities = len(self.cost_matrix)
        
        # Updated: Initialize pheromones to exactly 1.0 across all edges
        self.pheromones = np.ones((self.num_cities, self.num_cities)) * 1.0
        
        # Precompute visibility heuristics (1 / distance)
        self.heuristic = np.zeros_like(self.cost_matrix)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.heuristic = np.where(self.cost_matrix > 0, 1.0 / self.cost_matrix, 0)

    def run(self):
        # Execute the main optimization loop across all epochs to find the best route.
        best_tour = None
        best_cost = float('inf')
        best_iteration = 0 # Track the iteration of convergence

        try:
            for epoch in range(self.max_epochs):
                tours = self._build_colony_tours()
                self._update_pheromones(tours)
                
                # Identify the optimal route in the current iteration
                for tour, cost in tours:
                    if cost < best_cost:
                        best_cost = cost
                        best_tour = tour
                        best_iteration = epoch + 1 # Save the 1-indexed epoch
        except Exception as e:
            print(f"Execution failed: {e}")
            
        return best_tour, best_cost, best_iteration

    def _build_colony_tours(self):
        # Have all ants in the colony complete their individual tours and gather their costs.
        tours = []
        for ant in range(self.num_ants):
            tour = self._find_single_tour()
            if tour:
                cost = self._calculate_tour_cost(tour)
                tours.append((tour, cost))
        return tours

    def _find_single_tour(self):
        # Guide a single ant through the entire graph step-by-step to build a complete path.
        tracker = AntTour(self.num_cities)
        try:
            # Place the ant at a random starting city
            start_city = np.random.randint(self.num_cities)
            tracker.add_city(start_city)
            visited = {start_city}

            # Complete the graph traversal step-by-step
            while len(tracker) < self.num_cities:
                current = tracker.current_city()
                next_city = self._select_next_city(current, visited)
                tracker.add_city(next_city)
                visited.add(next_city)
                
            return tracker.get_sequence()
        except Exception:
            return None

    def _select_next_city(self, current, visited):
        # Choose the next city for an ant using pheromone levels and distance heuristics.
        probabilities = np.zeros(self.num_cities)
        for city in range(self.num_cities):
            if city not in visited:
                # Standard state-transition formula balancing pheromones and visibility
                pheromone_factor = self.pheromones[current][city] ** self.alpha
                heuristic_factor = self.heuristic[current][city] ** self.beta
                probabilities[city] = pheromone_factor * heuristic_factor
                
        total_prob = np.sum(probabilities)
        if total_prob == 0:
            # Fallback pathing selection rule for isolated nodes
            remaining = list(set(range(self.num_cities)) - visited)
            return np.random.choice(remaining)
            
        # Normalize probability weights
        probabilities = probabilities / total_prob
        return np.random.choice(range(self.num_cities), p=probabilities)

    def _calculate_tour_cost(self, tour):
        # Calculate the total distance of a complete round-trip route across all cities.
        total_cost = 0
        try:
            for i in range(len(tour)):
                city_a = tour[i]
                city_b = tour[(i + 1) % self.num_cities]
                dist = self.cost_matrix[city_a][city_b]
                
                # Error handling for disconnected graphs (0 distance between distinct cities)
                if dist <= 0 and city_a != city_b:
                    return float('inf')
                    
                total_cost += dist
            return total_cost
        except IndexError:
            return float('inf')

    def _update_pheromones(self, tours):
        # Evaporate old pheromones and lay down new tracks based on tour performance.
        self.pheromones *= (1 - self.rho)
        
        # Deposit new pheromones using updated Q parameter
        for tour, cost in tours:
            if cost > 0 and cost != float('inf'):
                deposit_amount = self.Q / cost
                for i in range(len(tour)):
                    city_a = tour[i]
                    city_b = tour[(i + 1) % self.num_cities]
                    # Update undirected edges symmetrically
                    self.pheromones[city_a][city_b] += deposit_amount
                    self.pheromones[city_b][city_a] += deposit_amount


def read_input_file(file_path):
    """
    Parses structural distance matrix sets from a plain text layout.
    """
    matrices = []
    current_matrix = []
    
    try:
        with open(file_path, 'r') as f:
            for line in f:
                line = line.strip()
                
                # Skip completely blank lines but save any matrix built so far
                if not line:
                    if current_matrix:
                        matrices.append(current_matrix)
                        current_matrix = []
                    continue
                
                # Skip text header lines like "Case", "Cities", or "Dimension"
                if any(w in line.lower() for w in ["case", "cities", "matrix", "dimension"]):
                    if current_matrix:
                        matrices.append(current_matrix)
                        current_matrix = []
                    continue
                
                # Attempt to parse a row of numbers for the distance matrix
                try:
                    row = [float(val) for val in line.split()]
                    if len(row) <= 1:
                        if current_matrix:
                            matrices.append(current_matrix)
                            current_matrix = []
                        continue
                        
                    current_matrix.append(row)
                    if len(current_matrix) == len(row):
                        matrices.append(current_matrix)
                        current_matrix = []
                        
                except ValueError:
                    continue
                    
            if current_matrix:
                matrices.append(current_matrix)
                
        # Return only fully formed square matrices
        return [m for m in matrices if len(m) > 0 and len(m) == len(m[0])]
        
    except FileNotFoundError:
        print(f"Error: Missing initialization file path '{file_path}'")
        return []


# Main Execution Block
if __name__ == "__main__":
    if not os.path.exists(INPUT_FILE):
        print(f"Execution Error: Missing target file {INPUT_FILE}. Make sure the file is uploaded to your notebook environment!")
    else:
        matrices = read_input_file(INPUT_FILE)
        epochs = 100  # Updated Iteration limit
        output_buffer = []

        for idx, matrix in enumerate(matrices):
            n_cities = len(matrix)
            case_num = idx + 1
            output_buffer.append(f"Case {case_num}")

            # Scenario 1: Heuristic Visibility-Dominated Exploration (beta = 3.0)
            aco_1 = AntColonyOptimization(
                cost_matrix=matrix, num_ants=n_cities, max_epochs=epochs,
                alpha=1.0, beta=3.0, rho=0.5
            )
            tour_1, cost_1, iter_1 = aco_1.run()

            # Scenario 2: Pheromone History-Dominated Exploitation (alpha = 2.0)
            aco_2 = AntColonyOptimization(
                cost_matrix=matrix, num_ants=n_cities, max_epochs=epochs,
                alpha=2.0, beta=1.0, rho=0.3
            )
            tour_2, cost_2, iter_2 = aco_2.run()

            # Clean Comparison: Pick the true absolute best scenario result
            if cost_1 <= cost_2:
                best_tour = tour_1
                best_cost = cost_1
                best_iter = iter_1
            else:
                best_tour = tour_2
                best_cost = cost_2
                best_iter = iter_2

            # Re-align tour path format to ensure it launches from vertex 0
            if best_tour:
                if 0 in best_tour:
                    offset = best_tour.index(0)
                    best_tour = best_tour[offset:] + best_tour[:offset]
                
                full_loop = best_tour + [best_tour[0]]
                output_buffer.append(f"Tour: {'->'.join(map(str, full_loop))}")
                
                # Updated output string with tracked iterations
                output_buffer.append(f"Cost: {best_cost:.0f}, Iterations: {best_iter}")

        final_output = "\n".join(output_buffer)

        # Secure file modification sequences
        if os.path.exists(OUTPUT_FILE):
            try:
                os.remove(OUTPUT_FILE)
            except Exception:
                pass

        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            f.write(final_output)
            f.flush()
            os.fsync(f.fileno())
        
        # Display the results directly in the console as well as saving to file
        print(final_output)
        print("-" * 30)
        print(f"Compilation complete! Results logged into '{OUTPUT_FILE}' for group {GROUP_ID}.")