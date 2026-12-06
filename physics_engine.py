
import pygame
import math
import numpy as np

pygame.init()

CAR = pygame.image.load("car.png")
CAR = pygame.transform.scale_by(CAR, 0.3)

TRACK = pygame.image.load("test_map.png")
BORDER = pygame.image.load("test_map_border.png")
BORDER_MASK = pygame.mask.from_surface(BORDER)

images = [(TRACK, (0, 0)), (BORDER, (0, 0))]

disp = pygame.display.set_mode((TRACK.get_width(), TRACK.get_height()))
pygame.display.set_caption("Test Game")


def draw(disp, images):
    for img, pos in images:
        disp.blit(img, pos)


def blit_rotate(disp, image, top_left, angle):
    rotated_image = pygame.transform.rotate(image, angle)
    original_rect = image.get_rect(topleft=top_left)
    rotated_rect = rotated_image.get_rect(center=original_rect.center)
    disp.blit(rotated_image, rotated_rect.topleft)


def get_collision_normal(mask, point, radius=8):
    x, y = map(int, point)
    width, height = mask.get_size()

    left = mask.get_at((max(0, x-radius), y))
    right = mask.get_at((min(width-1, x+radius), y))
    up = mask.get_at((x, max(0, y-radius)))
    down = mask.get_at((x, min(height-1, y+radius)))

    nx = int(not left) - int(not right)
    ny = int(not up) - int(not down)

    length = math.hypot(nx, ny)

    if length == 0:
        return None

    return nx / length, ny / length


class Car_class:
    def __init__(self, max_vel, rotation_vel):
        self.max_vel = max_vel
        self.velx = 0
        self.vely = 0
        self.rotation_vel = rotation_vel
        self.img = CAR
        self.angle = 0
        self.x = 100
        self.y = 300

    def rotate(self, left=False, right=False, dt=0):
        if left:
            self.angle += self.rotation_vel * dt
        elif right:
            self.angle -= self.rotation_vel * dt

    def draw(self, disp):
        blit_rotate(disp, self.img, (self.x, self.y), self.angle)

    def move(self, forward=False, backward=False, dt=0, turning=False):
        radians = math.radians(self.angle)

        dx = -math.sin(radians)
        dy = -math.cos(radians)

        rx = math.cos(radians)
        ry = -math.sin(radians)

        acceleration = 100
        grip = 8

        forward_vel = self.velx * dx + self.vely * dy
        lateral_vel = self.velx * rx + self.vely * ry

        forward_vel += acceleration * dt

        if turning:
            forward_vel *= max(0, 1 - 2 * dt)

        lateral_vel *= max(0, 1 - grip * dt)

        forward_vel = max(
            -self.max_vel * 0.5,
            min(self.max_vel, forward_vel)
        )

        self.velx = dx * forward_vel + rx * lateral_vel
        self.vely = dy * forward_vel + ry * lateral_vel

        self.x += self.velx * dt
        self.y += self.vely * dt

    def collide(self, mask, x=0, y=0):
        rotated_car = pygame.transform.rotate(self.img, self.angle)
        car_rect = self.img.get_rect(topleft=(self.x, self.y))
        rotated_rect = rotated_car.get_rect(center=car_rect.center)
        car_mask = pygame.mask.from_surface(rotated_car)

        offset = (rotated_rect.x - x, rotated_rect.y - y)

        return mask.overlap(car_mask, offset)

    def resolve_collision(self, normal, restitution=1):
        nx, ny = normal
        dot = self.velx * nx + self.vely * ny

        if dot > 0:
            self.velx -= (1 + restitution) * dot * nx
            self.vely -= (1 + restitution) * dot * ny

    def sensors(self, mask, x, y, angle, max_dist=200):
        radians = math.radians(angle)

        dx = -math.sin(radians)
        dy = -math.cos(radians)

        width, height = mask.get_size()

        for distance in range(max_dist):
            px = int(x + dx * distance)
            py = int(y + dy * distance)

            if not (0 <= px < width and 0 <= py < height):
                return distance

            if mask.get_at((px, py)):
                return distance

        return max_dist

    def draw_sensors(self, disp, mask):
        sensor_angles = [-60, -20, 20, 60]

        cx = self.x + self.img.get_width() / 2
        cy = self.y + self.img.get_height() / 2

        for offset in sensor_angles:
            angle = self.angle + offset
            radians = math.radians(angle)

            dx = -math.sin(radians)
            dy = -math.cos(radians)

            distance = self.sensors(mask, cx, cy, angle)

            end_x = int(cx + dx * distance)
            end_y = int(cy + dy * distance)

            pygame.draw.line(disp, (255, 0, 0), (int(cx), int(cy)), (end_x, end_y), )
            pygame.draw.circle(disp, (0, 255, 0), (end_x,end_y),4)

car = Car_class(300, 180)

run = True
clock = pygame.time.Clock()

while run:
    dt = clock.tick(60) / 1000

    draw(disp, images)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            run = False

        if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
            run = False

    keys = pygame.key.get_pressed()

    turning = keys[pygame.K_a] or keys[pygame.K_d]

    if keys[pygame.K_a]:
        car.rotate(left=True, dt=dt)

    if keys[pygame.K_d]:
        car.rotate(right=True, dt=dt)

    car.move(dt=dt, turning=turning)

    collision = car.collide(BORDER_MASK)

    if collision is not None:
        normal = get_collision_normal(BORDER_MASK, collision)

        if normal is not None:
            car.resolve_collision(normal)
            car.x -= normal[0] * 2
            car.y -= normal[1] * 2

    cx = car.x + car.img.get_width() / 2
    cy = car.y + car.img.get_height() / 2

    #SENSORS
    sensor_angles = [-60, -20, 20,60]
    sensor_values = [
        car.sensors(BORDER_MASK,cx,cy,car.angle + offset)
        for offset in sensor_angles
    ]

    sensor_values = np.array(sensor_values, dtype=np.float32) / 200

    car.draw_sensors(disp, BORDER_MASK)
    car.draw(disp)

    pygame.display.update()

pygame.quit()
print(sensor_values)