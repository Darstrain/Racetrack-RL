import pygame
import random
import matplotlib.pyplot as plt
import numpy as np


def control_points():
    point_count = random.randint(20,30)
    points = []
    # Adding points to the array of points (image is x=1200,y=600 approx)
    for i in range(point_count):
        x_coord, y_coord = (random.randint(100,1100), random.randint(50,550))
        points.append([x_coord, y_coord])
    return points
points = control_points()

# returns a vector perpendicular to 2 other vectors
def cross (p1,p2,p3):
    return (p2[0] - p1[0])*(p3[1] - p1[1]) - (p2[1] - p1[1])*(p3[0] - p1[0])
def Convex_hull(points):
    n = len(points)
    sorted_points = sorted(points)
    hull = []
    for i in range(n):
        while len(hull)>=2 and cross(hull[-2], hull[-1], sorted_points[i]) <=0:
            hull.pop()
        hull.append(sorted_points[i])
    lower_size = len(hull)+1
    for i in range(n - 2, -1, -1):
        while len(hull) >= lower_size and cross(hull[-2], hull[-1], sorted_points[i]) <= 0:
            hull.pop()
        hull.append(sorted_points[i])
    hull.pop()
    if len(hull) < 3:
        return []
    return hull

hull = Convex_hull(points)

def move_points(hull, max_dist = 400):
    hull = np.array(hull, dtype=float)
    modified = hull.copy()
    n = len(hull)
    index = random.randint(0,n-1)
    indices = [
        (index -2)%n,
        (index - 1) % n,
        index,
        (index + 1) % n
    ]
    centre = np.mean(hull, axis=0)
    midpoint = (hull[indices[0]] + hull[indices[2]]) / 2
    direction = midpoint - centre
    direction /= np.linalg.norm(direction)

    distance = random.uniform(200, max_dist)
    direction *= -1 #make it go inwards
    multipliers = [0.5, 1.0, 0.5,1.0]
    for i, multiplier in zip(indices, multipliers):
        modified[i] += direction * distance * multiplier
    return modified

modified_track = move_points(hull, max_dist = 600)

def segment_check(p1,p2,p3,p4):
    def orientation(a, b, c): # cross product positive = left, negative=right 0=colinnear
        return (
            (b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0])
        )
    o1 = orientation(p1, p2, p3)
    o2 = orientation(p1, p2, p4)
    o3 = orientation(p3, p4, p1)
    o4 = orientation(p3, p4, p2)
    return o1 * o2 < 0 and o3 * o4 < 0

def check_intersections(modified_points):
    n = len(modified_points)
    for i in range(n):
        p1 = modified_points[i]
        p2 = modified_points[(i+1)%n]
        for j in range(i+1,n):
            if j == i or j == (i + 1) % n:
                continue
            if i == 0 and j == n - 1:
                continue
            p3 = modified_points[j]
            p4 = modified_points[(j+1)%n]
        if segment_check(p1,p2,p3,p4):
            return ("intersect")

    return("no_intersection")
def temp_checker(modified_points):
    print(check_intersections(modified_points))


def plotter(points, hull,modified_track):
    '''
    plt.figure(figsize=(8, 8))
    hull = np.array(hull, dtype=float)
    points = np.array(points)
    plt.scatter(points[:,0], points[:,1], color="blue")
    closed_hull = np.vstack([hull, hull[0]])
    plt.plot(closed_hull[:, 0],closed_hull[:, 1],color="red")
    plt.axis("equal")'''
    modified_track = np.array(modified_track)
    closed_modified = np.vstack([modified_track, modified_track[0]])
    plt.figure(figsize=(8, 8))
    plt.scatter(modified_track[:, 0], modified_track[:, 1], color="blue")
    plt.plot(closed_modified[:, 0], closed_modified[:, 1], color="red")

    plt.axis("equal")
    plt.show()
#plotter(points, hull,modified_track)
for _ in range (1,10):
    points = control_points()
    hull = Convex_hull(points)
    modified_track = move_points(hull, max_dist = 600)
    plotter(points, hull, modified_track)
    temp_checker(modified_track)


