create database hotels;
use hotels;
 
 
 

CREATE TABLE Users (
    user_id INT AUTO_INCREMENT PRIMARY KEY,        -- internal PK
    role ENUM('USER','ADMIN') DEFAULT 'USER',
    email VARCHAR(100) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name VARCHAR(100),                       -- can be NULL initially for Admin
    phone VARCHAR(20),                            -- can be NULL initially for Admin
    city VARCHAR(50),                             -- can be NULL initially for Admin
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE Rooms (
    room_id INT AUTO_INCREMENT PRIMARY KEY,
    room_type VARCHAR(50) NOT NULL,
    total_rooms INT NOT NULL,
    available_rooms INT NOT NULL,
    price DECIMAL(10,2) NOT NULL
);

CREATE TABLE Bookings (
    booking_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    room_id INT NOT NULL,
    -- ML features
    lead_time INT,
    market_segment_type VARCHAR(50),
    no_of_children INT DEFAULT 0,
    no_of_adults INT DEFAULT 1,
    arrival_date DATE,
    arrival_month INT,
    no_of_previous_cancellations INT DEFAULT 0,
    room_type_reserved VARCHAR(50),
    no_of_week_nights INT,
    no_of_weekend_nights INT,
    repeated_guest BOOLEAN DEFAULT 0,
    type_of_meal_plan VARCHAR(50),
    no_of_special_requests INT,
    avg_price_per_room DECIMAL(10,2),
    -- system attributes
    booking_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    cancellation_prediction DECIMAL(5,4),
    status ENUM('Active', 'Cancelled', 'Completed') DEFAULT 'Active',
    FOREIGN KEY (user_id) REFERENCES Users(user_id),
    FOREIGN KEY (room_id) REFERENCES Rooms(room_id),
    UNIQUE(user_id, room_id, arrival_date)
);

-- Indexes
CREATE INDEX idx_bookings_user ON Bookings(user_id);
CREATE INDEX idx_bookings_room ON Bookings(room_id);



-- Index
 

CREATE TABLE History (
    history_id INT AUTO_INCREMENT PRIMARY KEY,
    user_id INT NOT NULL,
    booking_id INT NOT NULL,
    cancellation_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (user_id) REFERENCES Users(user_id),
    FOREIGN KEY (booking_id) REFERENCES Bookings(booking_id)
);

-- Index
CREATE INDEX idx_history_user ON History(user_id);

CREATE TABLE Overbooking (
    overbooking_id INT AUTO_INCREMENT PRIMARY KEY,
    booking_id INT NOT NULL,
    status ENUM('Pending','Resolved') DEFAULT 'Pending',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (booking_id) REFERENCES Bookings(booking_id)
);

CREATE INDEX idx_overbooking_booking ON Overbooking(booking_id);