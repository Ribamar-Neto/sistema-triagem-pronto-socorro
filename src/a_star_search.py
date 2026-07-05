import heapq
import math

class Node:
  def __init__(self, state, parent=None, action=None, path_cost=0):
    self.state = state
    self.parent = parent
    self.action = action
    self.path_cost = path_cost

  def __lt__(self, other):
    return self.path_cost < other.path_cost

  def __repr__(self):
    return f"<Node {self.state}>"


class Problem:
  def __init__(self, initial_state, goal_state=None):
    self.initial_state = initial_state
    self.goal_state = goal_state

  def actions(self, state):
    raise NotImplementedError

  def result(self, state, action):
    raise NotImplementedError

  def is_goal(self, state):
    return state == self.goal_state

  def action_cost(self, s, action, s1):
    return 1

def solution(node):
  actions = []
  total_cost = node.path_cost
  curr = node
  while curr.parent is not None:
    actions.append(curr.action)
    curr = curr.parent
  return actions[::-1], total_cost

def expand(problem, node):
  s = node.state
  for action in problem.actions(s):
    s1 = problem.result(s, action)
    cost = node.path_cost + problem.action_cost(s, action, s1)
    yield Node(state=s1, parent=node, action=action, path_cost=cost)


def a_star_search(problem, h_func):
  node = Node(problem.initial_state)
  frontier = []
  # f(n) = g(n) + h(n)
  f_n = h_func(node) + node.path_cost
  heapq.heappush(frontier, (f_n, node))
  reached = {problem.initial_state: node}
  while frontier:
    if not frontier:
      return None, float('inf')
    priority, node = heapq.heappop(frontier)
    if problem.is_goal(node.state):
      return solution(node)
    for child in expand(problem, node):
      s = child.state
      if s not in reached or child.path_cost < reached[s].path_cost:
        reached[s] = child
        f_n_child = h_func(child) + child.path_cost
        heapq.heappush(frontier, (f_n_child, child))
  return None, float('inf')


def risco(p_alta, tempo_espera, tau=1):
  return p_alta * math.exp(tempo_espera / tau)


class TriagemProblem(Problem):
  def __init__(self, pacientes, tau=1):
    super().__init__(tuple(sorted(pacientes)), goal_state=())
    self.tau = tau

  def actions(self, state):
    return [id for (id, p_alta, tempo_espera) in state]

  def result(self, state, action):
    restantes = [(id, p_alta, tempo_espera + 1)
                 for (id, p_alta, tempo_espera) in state if id != action]
    return tuple(sorted(restantes))

  def action_cost(self, s, action, s1):
    return sum(risco(p_alta, tempo_espera, self.tau)
               for (id, p_alta, tempo_espera) in s1)

  def h_func(self, node):
    if not node.state:
      return 0.0
    # todos os pacientes restantes tem o mesmo tempo de espera (incremento uniforme)
    t = node.state[0][2]
    ps = sorted((p_alta for (id, p_alta, tempo_espera) in node.state), reverse=True)
    total = 0.0
    mult = 0.0
    for r, p_alta in enumerate(ps):
      total += p_alta * mult
      mult += math.exp((t + r + 1) / self.tau)
    return total
