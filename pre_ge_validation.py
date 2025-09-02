import great_expectations as ge
from great_expectations.core.batch import RuntimeBatchRequest
from sqlalchemy import create_engine
import pandas as pd
import logging
import os
import json
from datetime import datetime

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('raw_data_validation')

# Connect to MariaDB
DB_URL = "mysql+pymysql://animesh:animesh123@localhost:3306/student_depression_db"
engine = create_engine(DB_URL)

def run_pre_data_validation():
    """
    Validates the depression_data table before preprocessing.
    Returns validation results as a dictionary for Airflow XCom.
    """
    # Define table name
    table_name = "depression_data"

    # Create Great Expectations context
    context = ge.get_context()

    # Add SQL datasource
    try:
        context.add_datasource(
            name="mariadb_raw_datasource",
            class_name="Datasource",
            execution_engine={
                "class_name": "SqlAlchemyExecutionEngine",
                "connection_string": DB_URL
            },
            data_connectors={
                "default_runtime_data_connector": {
                    "class_name": "RuntimeDataConnector",
                    "batch_identifiers": ["default_identifier"]
                }
            }
        )
        logger.info("Successfully added SQL datasource")
    except Exception as e:
        logger.error(f"Datasource already exists or error: {e}")

    # Define expectation suite
    expectation_suite_name = "raw_data_suite"
    context.add_or_update_expectation_suite(expectation_suite_name)

    # Create RuntimeBatchRequest
    batch_request = RuntimeBatchRequest(
        datasource_name="mariadb_raw_datasource",
        data_connector_name="default_runtime_data_connector",
        data_asset_name="depression_data_asset",
        runtime_parameters={"query": f"SELECT * FROM {table_name}"},
        batch_identifiers={"default_identifier": "mariadb_batch_raw"}
    )

    validator = context.get_validator(
        batch_request=batch_request,
        expectation_suite_name=expectation_suite_name
    )

    logger.info("Setting up RAW DATA validation expectations...")
    logger.info("=" * 60)

    # Define required columns
    required_columns = [
        "Gender", "Age", "City", "Profession", "Academic Pressure",
        "Work Pressure", "CGPA", "Study Satisfaction", "Job Satisfaction",
        "Sleep Duration", "Dietary Habits", "Degree",
        "Have you ever had suicidal thoughts ?", "Work/Study Hours",
        "Financial Stress", "Family History of Mental Illness", "Depression"
    ]

    # Data Completeness Validation
    for column in ["Gender", "Age", "Depression"]:
        validator.expect_column_values_to_not_be_null(column, mostly=1.0)
    for column in [c for c in required_columns if c not in ["Gender", "Age", "Depression"]]:
        validator.expect_column_values_to_not_be_null(column, mostly=0.95)

    # Data Type Validation
    validator.expect_column_values_to_be_of_type("Age", "DOUBLE")
    validator.expect_column_values_to_be_of_type("Academic Pressure", "DOUBLE")
    validator.expect_column_values_to_be_of_type("Work Pressure", "DOUBLE")
    validator.expect_column_values_to_be_of_type("CGPA", "DOUBLE")
    validator.expect_column_values_to_be_of_type("Study Satisfaction", "DOUBLE")
    validator.expect_column_values_to_be_of_type("Job Satisfaction", "DOUBLE")
    validator.expect_column_values_to_be_of_type("Work/Study Hours", "DOUBLE")
    validator.expect_column_values_to_be_of_type("Financial Stress", "DOUBLE")

    # Value Range Validation
    validator.expect_column_values_to_be_between("Age", min_value=18, max_value=35, mostly=1.0)  # Updated to 18-35
    validator.expect_column_values_to_be_between("Academic Pressure", min_value=0, max_value=10, mostly=0.99)
    validator.expect_column_values_to_be_between("Work Pressure", min_value=0, max_value=10, mostly=0.99)
    validator.expect_column_values_to_be_between("CGPA", min_value=0, max_value=10, mostly=0.99)
    validator.expect_column_values_to_be_between("Study Satisfaction", min_value=0, max_value=10, mostly=0.99)
    validator.expect_column_values_to_be_between("Job Satisfaction", min_value=0, max_value=10, mostly=0.99)
    validator.expect_column_values_to_be_between("Work/Study Hours", min_value=0, max_value=24, mostly=0.99)
    validator.expect_column_values_to_be_between("Financial Stress", min_value=0, max_value=10, mostly=0.99)

    # Categorical Value Validation
    validator.expect_column_values_to_be_in_set("Gender", ["Male", "Female", "Other"])  # Updated to include Other
    validator.expect_column_values_to_be_in_set(
        "Have you ever had suicidal thoughts ?", ["Yes", "No"]
    )
    validator.expect_column_values_to_be_in_set(
        "Family History of Mental Illness", ["Yes", "No"]
    )
    validator.expect_column_values_to_be_in_set("Depression", [0, 1])

    # Data Structure Validation
    validator.expect_table_row_count_to_be_between(min_value=100, max_value=100000)
    validator.expect_table_column_count_to_equal(value=17)

    # Statistical Validation
    validator.expect_column_mean_to_be_between("Age", min_value=18, max_value=35)  # Updated to 18-35
    validator.expect_column_mean_to_be_between("Academic Pressure", min_value=0, max_value=10)
    validator.expect_column_mean_to_be_between("Work Pressure", min_value=0, max_value=10)
    validator.expect_column_mean_to_be_between("CGPA", min_value=0, max_value=10)
    validator.expect_column_mean_to_be_between("Financial Stress", min_value=0, max_value=10)
    validator.expect_column_mean_to_be_between("Depression", min_value=0.01, max_value=0.5)  # Expected to fail

    # Additional Validation
    validator.expect_compound_columns_to_be_unique(column_list=required_columns)

    logger.info("All raw data expectations set. Running validation...")

    # Save expectation suite
    validator.save_expectation_suite(discard_failed_expectations=False)

    # Run validation
    validation_result = validator.validate()

    # Results Reporting
    logger.info("\n" + "=" * 60)
    logger.info("RAW DATA VALIDATION SUMMARY")
    logger.info("=" * 60)
    logger.info(f"Overall Success         : {'✅ PASS' if validation_result.success else '❌ FAIL'}")
    logger.info(f"Total Expectations      : {validation_result.statistics['evaluated_expectations']}")
    logger.info(f"Successful Expectations : {validation_result.statistics['successful_expectations']}")
    logger.info(f"Failed Expectations     : {validation_result.statistics['unsuccessful_expectations']}")

    if validation_result.statistics['unsuccessful_expectations'] > 0:
        failure_rate = (validation_result.statistics['unsuccessful_expectations'] /
                       validation_result.statistics['evaluated_expectations']) * 100
        logger.info(f"Failure Rate           : {failure_rate:.1f}%")

    logger.info("\n" + "=" * 60)
    logger.info("DETAILED VALIDATION RESULTS")
    logger.info("=" * 60)

    failed_expectations = []
    for idx, result in enumerate(validation_result.results, 1):
        expectation_type = result.expectation_config.expectation_type
        column = result.expectation_config.kwargs.get('column', 'N/A')
        logger.info(f"\n{idx}. {expectation_type}")
        logger.info("-" * 50)
        logger.info(f"  Column              : {column}")
        success_indicator = "✅ PASS" if result.success else "❌ FAIL"
        logger.info(f"  Status              : {success_indicator}")
        if not result.success:
            if "unexpected_percent" in result.result:
                logger.info(f"  Unexpected %        : {result.result['unexpected_percent']:.2f}%")
            if "unexpected_count" in result.result:
                logger.info(f"  Unexpected Count    : {result.result['unexpected_count']}")
            if "observed_value" in result.result:
                logger.info(f"  Observed Value      : {result.result['observed_value']}")
            failed_expectations.append({
                'expectation': expectation_type,
                'column': column,
                'details': result.result
            })

    if failed_expectations:
        logger.error("\n" + "=" * 60)
        logger.error("REMAINING ISSUES")
        logger.error("=" * 60)
        logger.error("🔍 Issues found in raw data:")
        for failure in failed_expectations:
            logger.error(f"  • {failure['column']}: {failure['expectation']}")
        logger.error("\nThese issues should be addressed in preprocessing.")
    else:
        logger.info("\n🎉 All raw data validation checks passed!")


if __name__ == "__main__":
    run_pre_data_validation()