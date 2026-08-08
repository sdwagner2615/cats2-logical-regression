import logging
import requests
import time
import yaml

# Set up logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(module)s:%(lineno)d - %(message)s')

# Load configuration
with open('config.yaml') as f:
    config = yaml.safe_load(f)

# Globals for cooldown management
cooldown_window = None
cooldown_until = None
action_list = []


def in_cooldown(action: str) -> bool:
    """
    Check if the system is in cooldown based on recent actions. If not, record the action.
    """
    global cooldown_window
    global cooldown_until
    global action_list
    
    current_time = time.time()
    if cooldown_until and current_time < cooldown_until:
        logging.info("In cooldown, skipping action")
        return True  # In cooldown
    else:
        # Record action
        action_list.append((current_time, action))
        # Clean old actions
        action_list[:] = [(t, a) for t, a in action_list if current_time - t < config['cooldown']['time_window'] * 2]
        # Check for cycles
        cycles = 0
        prev = None
        for _, a in action_list:
            if prev == 'open' and a == 'close':
                cycles += 1
            prev = a
        if cycles >= config['cooldown']['cycle_threshold']:
            cooldown_until = current_time + config['cooldown']['duration']
            logging.info(f"Cooldown triggered: {cycles} cycles in {config['cooldown']['time_window']}s, cooling for {config['cooldown']['duration']}s")
        return False  # Not in cooldown


def open_cover(entity_id):
    """
    Open the specified cover entity in Home Assistant.
    """
    if in_cooldown('open'):  # Check and record action for cooldown
        return  # Skip action if in cooldown
    
    logging.info(f"Opening cover: {entity_id}")
    url = f"{config['homeassistant']['url']}/api/services/cover/open_cover"
    headers = {
        "Authorization": f"Bearer {config['homeassistant']['token']}",
        "Content-Type": "application/json"
    }
    data = {"entity_id": entity_id}
    response = requests.post(url, headers=headers, json=data)
    
    # If the request failed, log the error but do not raise an exception to avoid crashing the app.
    if response.status_code != 200:
        logging.error(f"Failed to open cover: {response.status_code} {response.text}")
        return

    return response.json()

def close_cover(entity_id):
    """
    Close the specified cover entity in Home Assistant.
    """
    if in_cooldown('close'):  # Check and record action for cooldown
        logging.info("In cooldown, continuing close action.")
        pass  # Skip action if in cooldown
    
    logging.info(f"Closing cover: {entity_id}")
    url = f"{config['homeassistant']['url']}/api/services/cover/close_cover"
    headers = {
        "Authorization": f"Bearer {config['homeassistant']['token']}",
        "Content-Type": "application/json"
    }
    data = {"entity_id": entity_id}
    response = requests.post(url, headers=headers, json=data)

    # If the request failed, log the error but do not raise an exception to avoid crashing the app.
    if response.status_code != 200:
        logging.error(f"Failed to close cover: {response.status_code} {response.text}")
        return

    return response.json()