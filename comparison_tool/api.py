from flask import Blueprint, jsonify, request
from comparison_tool.train_manager import train_manager

api_bp = Blueprint('api', __name__)


@api_bp.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


@api_bp.route('/tasks', methods=['GET'])
def get_tasks():
    tasks = train_manager.get_all_tasks()
    return jsonify({'tasks': tasks})


@api_bp.route('/tasks/<task_id>', methods=['GET'])
def get_task(task_id):
    task = train_manager.get_task(task_id)
    if task is None:
        return jsonify({'error': 'Task not found'}), 404
    return jsonify(task.get_summary())


@api_bp.route('/tasks', methods=['POST'])
def create_task():
    data = request.get_json()
    
    vecenv_type = data.get('vecenv_type', 'dummy')
    n_envs = int(data.get('n_envs', 4))
    total_timesteps = int(data.get('total_timesteps', 10000))
    env_name = data.get('env_name', 'CartPole-v1')
    
    if vecenv_type not in ['dummy', 'subproc']:
        return jsonify({'error': 'Invalid vecenv_type. Must be "dummy" or "subproc"'}), 400
    
    task_id = train_manager.create_and_start(
        vecenv_type=vecenv_type,
        n_envs=n_envs,
        total_timesteps=total_timesteps,
        env_name=env_name
    )
    
    return jsonify({
        'task_id': task_id,
        'message': 'Task created and started successfully'
    }), 201


@api_bp.route('/tasks/compare', methods=['POST'])
def create_comparison():
    data = request.get_json()
    
    n_envs = int(data.get('n_envs', 4))
    total_timesteps = int(data.get('total_timesteps', 10000))
    env_name = data.get('env_name', 'CartPole-v1')
    
    task_id_dummy = train_manager.create_and_start(
        vecenv_type='dummy',
        n_envs=n_envs,
        total_timesteps=total_timesteps,
        env_name=env_name
    )
    
    task_id_subproc = train_manager.create_and_start(
        vecenv_type='subproc',
        n_envs=n_envs,
        total_timesteps=total_timesteps,
        env_name=env_name
    )
    
    return jsonify({
        'tasks': [
            {'task_id': task_id_dummy, 'vecenv_type': 'dummy'},
            {'task_id': task_id_subproc, 'vecenv_type': 'subproc'}
        ],
        'message': 'Comparison tasks created and started successfully'
    }), 201


@api_bp.route('/tasks/<task_id>/stop', methods=['POST'])
def stop_task(task_id):
    success = train_manager.stop_task(task_id)
    if success:
        return jsonify({'message': 'Task stopped successfully'})
    else:
        return jsonify({'error': 'Task not found or not running'}), 404


@api_bp.route('/tasks/clear', methods=['POST'])
def clear_completed():
    train_manager.clear_completed_tasks()
    return jsonify({'message': 'Completed tasks cleared'})


@api_bp.route('/comparison', methods=['GET'])
def get_comparison():
    tasks = train_manager.get_all_tasks()
    
    dummy_tasks = [t for t in tasks if t['vecenv_type'] == 'dummy']
    subproc_tasks = [t for t in tasks if t['vecenv_type'] == 'subproc']
    
    return jsonify({
        'dummy_tasks': dummy_tasks,
        'subproc_tasks': subproc_tasks,
        'all_tasks': tasks
    })
